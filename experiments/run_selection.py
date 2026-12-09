"""E8: parent selection study for the GA.

Tournament selection is compared with four roulette-wheel variants (classic roulette,
sigma-scaled roulette, rank-based roulette and stochastic universal sampling) on the
12-team league (seed 1), 20,000 evaluation units, 10 seeds, for the default (0.02) and
the tuned (0.002) mutation rate. Everything else is the default GA.
Output: results/selection_study/runs.csv
Usage:  python experiments/run_selection.py
"""
from __future__ import annotations

import csv
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsched.evolution import EAConfig, run_ea   # noqa: E402
from tsched.instance import Instance            # noqa: E402
from tsched.selection import METHODS            # noqa: E402

INSTANCE = ROOT / "data/instances/league_n12_s1.json"
SEEDS = list(range(1, 11))
RATES = [0.02, 0.002]


def task(args):
    method, rate, seed = args
    inst = Instance.from_json(INSTANCE)
    r = run_ea(inst, EAConfig(max_evaluations=20_000, seed=seed, selection=method,
                              mutation_rate=rate), log_every=10**9)
    row = {"selection": method, "mutation_rate": rate, "seed": seed,
           "seconds": round(r.seconds, 3), "generations": r.generations}
    row.update(r.evaluation.as_dict())
    return row


def main():
    out = ROOT / "results/selection_study"
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(m, rate, s) for rate in RATES for m in METHODS for s in SEEDS]
    with Pool(2) as pool:
        rows = pool.map(task, tasks)
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out / "runs.csv")


if __name__ == "__main__":
    main()
