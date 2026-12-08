"""E7: scalability probe beyond the main test sizes.

Leagues of 24 and 32 teams (instance seed 1): tuned GA and tuned MA with the same budget
rule as the main experiments (2,500 x (n - 4) evaluation units, delta charge 1/15),
three seeds each. Backtracking is run on 24, 32 and 40 teams with a (n - 4)-second limit.
Output: results/scalability/runs.csv
Usage:  python experiments/scalability_probe.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsched.constraints import evaluate                      # noqa: E402
from tsched.constructive import backtracking_search          # noqa: E402
from tsched.evolution import EAConfig, run_ea                # noqa: E402
from tsched.instance import make_instance                    # noqa: E402

RATE = {"GA": 0.002, "MA": 0.01}


def main():
    out = ROOT / "results/scalability"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "algorithm", "seed", "seconds", "first_solution_seconds", "penalty",
                    "feasible", "hard_total", "generations"])
        for n in (24, 32, 40):
            inst = make_instance(n, seed=1)
            r = backtracking_search(inst, node_limit=10**9, time_limit=float(n - 4))
            ev = evaluate(inst, r.schedule, True)
            w.writerow([n, "Backtracking", 0, round(r.seconds, 3),
                        round(r.first_solution_seconds, 4), round(ev.penalty, 4),
                        ev.feasible, ev.hard_total, ""])
            f.flush()
            print(n, "BT", ev.penalty, flush=True)
            if n == 40:
                continue
            for algo in ("MA", "GA"):
                for seed in (1, 2, 3):
                    cfg = EAConfig(max_evaluations=2500 * (n - 4), seed=seed,
                                   mutation_rate=RATE[algo], local_search=(algo == "MA"))
                    res = run_ea(inst, cfg, log_every=10**9)
                    ev = res.evaluation
                    w.writerow([n, algo, seed, round(res.seconds, 3), "", round(ev.penalty, 4),
                                ev.feasible, ev.hard_total, res.generations])
                    f.flush()
                    print(n, algo, seed, round(res.seconds, 1), ev.penalty, flush=True)


if __name__ == "__main__":
    main()
