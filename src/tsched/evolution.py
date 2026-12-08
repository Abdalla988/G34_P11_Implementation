"""Genetic Algorithm, Memetic Algorithm and the equal-budget random-search baseline.

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.

GA loop (generational, elitist):
  initialise (seeded + random) -> repair -> evaluate
  repeat: elitism -> tournament selection -> crossover (OX/PMX + row-wise uniform)
          -> per-gene mutation -> repair -> evaluate
  until the evaluation budget or the time limit is used up.

MA = the same loop plus one extra step: each offspring, with probability `ls_prob`,
is improved by two memes applied in turn:
  1. slot_local_search (fastls.py), a best-improvement descent on kick-off slots that
     uses exact delta evaluation (rest, rest mismatch, slot balance, venue, capacity);
  2. orientation_descent, which tries to undo home/away flips that add breaks or
     clashes, scored with full evaluations.
Improvements are written back into the chromosome (Lamarckian learning).

Budgets: experiments give GA, MA and random search an equal budget of evaluation units,
which do not depend on machine load and so give bit-for-bit reproducible runs:
    units = full evaluations + delta_cost * delta evaluations
The default delta_cost = 1/15 was first thought to be a measured ratio; the audit showed
that the measurement included an extra structural check. Re-measured, one delta
evaluation costs about 1/5 of a bare full evaluation but only 1/28 to 1/63 of the full
cost of producing a GA offspring, so "equal effort" depends on the accounting. The
experiments therefore also run delta_cost = 1/4 and 1/40 (documentation/methodology_notes.md
section 3). Wall-clock time is recorded for every run as well.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import numpy as np

from .constraints import Evaluator, Evaluation, evaluate
from .selection import Selector
from .fastls import slot_local_search
from .instance import Instance
from .operators import crossover, mutate, repair, seeded
from .schedule import Chromosome, Codec, Schedule


@dataclass
class EAConfig:
    population_size: int = 60
    max_evaluations: float = 20_000      # budget in evaluation units (see module doc)
    time_limit: float | None = None      # optional wall-clock cap in seconds
    delta_cost: float = 1 / 15           # charge per delta evaluation in units (see module doc)
    max_generations: int = 10**9
    crossover_rate: float = 0.9
    mutation_rate: float = 0.02          # per gene
    selection: str = "tournament"        # tournament, roulette, roulette_sigma, roulette_rank, sus
    tournament_k: int = 3
    rank_pressure: float = 1.7           # linear-ranking pressure s for roulette_rank
    elitism: int = 2
    perm_crossover: str = "ox"           # "ox" or "pmx"
    use_repair: bool = True
    seed_fraction: float = 1.0           # share of the initial population from seeded()
    # memetic part (ignored when local_search is False)
    local_search: bool = False
    ls_prob: float = 0.5
    ls_steps: int = 60
    ls_max_fail: int = 15
    ls_flip_tries: int = 6               # orientation descent attempts (full evaluations)
    seed: int = 0

    def label(self) -> str:
        return "MA" if self.local_search else "GA"


@dataclass
class RunResult:
    algorithm: str
    best: Chromosome | None
    schedule: Schedule
    evaluation: Evaluation
    evaluations: int
    generations: int
    seconds: float
    history: list = field(default_factory=list)
    ls_calls: int = 0
    ls_improvements: int = 0
    delta_evaluations: int = 0
    config: dict = field(default_factory=dict)
    units: float = 0.0

    def summary(self) -> dict:
        d = {"algorithm": self.algorithm, "evaluations": self.evaluations,
             "units": round(self.units, 1),
             "delta_evaluations": self.delta_evaluations, "generations": self.generations,
             "seconds": round(self.seconds, 3), "ls_calls": self.ls_calls,
             "ls_improvements": self.ls_improvements}
        d.update(self.evaluation.as_dict())
        return d


def orientation_descent(c: Chromosome, ev: Evaluation, codec: Codec,
                        evaluator: Evaluator, rng, tries: int):
    """Second meme: try toggling home/away orientations, keeping a toggle only when the
    full penalty decreases (each try is one full evaluation). Candidates in priority
    order: pairs hosted at a blacked-out ground (H4), pairs in a same-day ground clash
    (H3), pairs that deviate from the canonical low-break orientation, then random."""
    inst = codec.inst
    k = inst.n - 1
    sch = codec.decode(c)
    rr = np.arange(inst.R)[:, None]
    venue = inst.home_venue_arr[sch.home]
    urgent = []
    for r, m in np.argwhere(inst.blackout[venue, rr]):
        urgent.append((int(c.round_order[r % k]), int(m)))
    day = inst.slot_day[rr, sch.slot]
    key = venue * 100000 + day
    for r in range(inst.R):
        u, cnt = np.unique(key[r], return_counts=True)
        for kk in u[cnt > 1]:
            for m in np.nonzero(key[r] == kk)[0]:
                urgent.append((int(c.round_order[r % k]), int(m)))
    flipped = [tuple(int(v) for v in x) for x in np.argwhere(c.flip)]
    rng.shuffle(flipped)
    cand = list(dict.fromkeys(urgent + flipped))
    while len(cand) < tries:
        cand.append((int(rng.integers(c.flip.shape[0])), int(rng.integers(c.flip.shape[1]))))
    improved = False
    for b, m in cand[:tries]:
        nb = c.copy()
        nb.flip[b, m] = ~nb.flip[b, m]
        e2 = evaluator(codec.decode(nb))
        if e2.penalty < ev.penalty:
            c, ev, improved = nb, e2, True
    return c, ev, improved


def run_ea(inst: Instance, cfg: EAConfig, log_every: int = 1,
           on_progress=None, should_stop=None) -> RunResult:
    """Run the GA (cfg.local_search False) or the MA (cfg.local_search True).

    on_progress: optional callback that receives one history record per logged
                 generation (used by the GUI to draw the live convergence curve).
    should_stop: optional callable; when it returns True the run ends at the next
                 budget check and returns the best schedule found so far.
    Neither hook draws random numbers, so results stay reproducible from the seed.
    """
    rng = np.random.default_rng(cfg.seed)
    codec = Codec(inst)
    evaluator = Evaluator(inst)
    t0 = time.perf_counter()

    def units():
        return evaluator.count + cfg.delta_cost * stats["deltas"]

    def out_of_budget():
        if units() >= cfg.max_evaluations:
            return True
        if should_stop is not None and should_stop():
            return True
        return cfg.time_limit is not None and time.perf_counter() - t0 >= cfg.time_limit

    stats = {"ls_calls": 0, "ls_imp": 0, "deltas": 0}
    n_seed = int(round(cfg.seed_fraction * cfg.population_size))
    pop = [seeded(codec, rng) if i < n_seed else codec.random(rng)
           for i in range(cfg.population_size)]
    if cfg.use_repair:
        for c in pop:
            repair(c, codec, rng)
    fit = [evaluator(codec.decode(c)) for c in pop]

    history = []
    gen = 0

    def log():
        pens = np.array([e.penalty for e in fit])
        bi = int(pens.argmin())
        history.append({"generation": gen, "evaluations": evaluator.count,
                        "delta_evaluations": stats["deltas"], "units": round(units(), 1),
                        "seconds": round(time.perf_counter() - t0, 4),
                        "best_penalty": float(pens[bi]), "mean_penalty": float(pens.mean()),
                        "best_hard": fit[bi].hard_total, "best_soft": fit[bi].soft_total,
                        "feasible_share": float(np.mean([e.hard_total == 0 for e in fit]))})
        if on_progress is not None:
            on_progress(history[-1])

    log()
    while not out_of_budget() and gen < cfg.max_generations:
        gen += 1
        order = np.argsort([e.penalty for e in fit])
        new_pop = [pop[i].copy() for i in order[:cfg.elitism]]
        new_fit = [fit[i] for i in order[:cfg.elitism]]
        selector = Selector([e.penalty for e in fit], cfg.selection, rng, cfg.tournament_k,
                            cfg.rank_pressure, 2 * (cfg.population_size - cfg.elitism))
        while len(new_pop) < cfg.population_size and not out_of_budget():
            p1, p2 = pop[selector.pick()], pop[selector.pick()]
            child = (crossover(p1, p2, rng, cfg.perm_crossover)
                     if rng.random() < cfg.crossover_rate else p1.copy())
            mutate(child, cfg.mutation_rate, rng)
            if cfg.use_repair:
                repair(child, codec, rng)
            sch = codec.decode(child)
            ev = evaluator(sch)
            if cfg.local_search and rng.random() < cfg.ls_prob:
                slots, _, deltas, imp = slot_local_search(
                    inst, sch, ev.penalty, rng, cfg.ls_steps, cfg.ls_max_fail)
                stats["ls_calls"] += 1
                stats["deltas"] += deltas
                if imp:
                    child.slots = slots          # Lamarckian write-back
                    ev = evaluator(codec.decode(child))
                if cfg.ls_flip_tries:
                    child, ev, fimp = orientation_descent(child, ev, codec, evaluator,
                                                          rng, cfg.ls_flip_tries)
                    imp = imp or fimp
                stats["ls_imp"] += int(bool(imp))
            new_pop.append(child)
            new_fit.append(ev)
        if len(new_pop) < cfg.population_size:      # budget ran out mid-generation
            keep = np.argsort([e.penalty for e in fit])
            for i in keep:
                if len(new_pop) >= cfg.population_size:
                    break
                new_pop.append(pop[i])
                new_fit.append(fit[i])
        pop, fit = new_pop, new_fit
        if gen % log_every == 0:
            log()
    if history[-1]["generation"] != gen:
        log()
    bi = int(np.argmin([e.penalty for e in fit]))
    sched = codec.decode(pop[bi])
    final = evaluate(inst, sched, check_structure=True)
    return RunResult(cfg.label(), pop[bi], sched, final, evaluator.count, gen,
                     time.perf_counter() - t0, history, stats["ls_calls"],
                     stats["ls_imp"], stats["deltas"], asdict(cfg), units=units())


def random_search(inst: Instance, time_limit: float | None = None,
                  max_evaluations: int = 20_000, seed: int = 0,
                  use_repair: bool = True, seed_fraction: float = 1.0,
                  on_progress=None, should_stop=None) -> RunResult:
    """Best of many random repaired chromosomes (seeded like the GA's initial population)
    under the same evaluation budget: the equal-effort random baseline."""
    rng = np.random.default_rng(seed)
    codec = Codec(inst)
    evaluator = Evaluator(inst)
    t0 = time.perf_counter()
    best = best_ev = None
    history = []
    while evaluator.count < max_evaluations and (
            time_limit is None or time.perf_counter() - t0 < time_limit):
        if should_stop is not None and should_stop():
            break
        c = seeded(codec, rng) if rng.random() < seed_fraction else codec.random(rng)
        if use_repair:
            repair(c, codec, rng)
        ev = evaluator(codec.decode(c))
        if best_ev is None or ev.penalty < best_ev.penalty:
            best, best_ev = c, ev
        if evaluator.count % 60 == 0:
            history.append({"generation": evaluator.count // 60,
                            "evaluations": evaluator.count, "delta_evaluations": 0,
                            "seconds": round(time.perf_counter() - t0, 4),
                            "best_penalty": best_ev.penalty, "mean_penalty": None,
                            "best_hard": best_ev.hard_total,
                            "best_soft": best_ev.soft_total, "feasible_share": None})
            if on_progress is not None:
                on_progress(history[-1])
    sched = codec.decode(best)
    return RunResult("RandomSearch", best, sched, evaluate(inst, sched, True),
                     evaluator.count, 0, time.perf_counter() - t0, history,
                     config={"time_limit": time_limit, "max_evaluations": max_evaluations,
                             "seed": seed, "use_repair": use_repair,
                             "seed_fraction": seed_fraction}, units=evaluator.count)
