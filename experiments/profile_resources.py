"""E6: run time and peak memory of every method on the same instances.

For each league size (instance seed 1) every method is run with the budget of the main
comparison (E1). Peak memory is the peak of the Python allocations made during the run,
measured with tracemalloc; tracing slows a run down, so the times reported in the main
tables come from E1/E3 (no tracing) and this script is used for memory only.
Output: results/resource_profile/runs.csv
Usage:  python experiments/profile_resources.py [sizes...]
"""
from __future__ import annotations

import csv
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsched.constraints import evaluate                                   # noqa: E402
from tsched.constructive import backtracking_search, berger_baseline, greedy_baseline  # noqa: E402
from tsched.evolution import EAConfig, random_search, run_ea             # noqa: E402
from tsched.instance import Instance                                      # noqa: E402

UNITS = {8: 10_000, 12: 20_000, 16: 30_000, 20: 40_000}
BT_SECONDS = {8: 4.0, 12: 8.0, 16: 12.0, 20: 16.0}
SEEDS = [1, 2, 3]


def one(inst, algo, seed):
    """Run one method under tracemalloc and return (schedule, seconds, peak MB)."""
    n = inst.n
    tracemalloc.start()
    t0 = time.perf_counter()
    if algo == "Berger":
        sch = berger_baseline(inst)
    elif algo == "Greedy":
        sch = greedy_baseline(inst)
    elif algo == "Backtracking":
        sch = backtracking_search(inst, node_limit=10**9, time_limit=BT_SECONDS[n]).schedule
    elif algo == "RandomSearch":
        sch = random_search(inst, max_evaluations=UNITS[n], seed=seed).schedule
    else:
        cfg = EAConfig(max_evaluations=UNITS[n], seed=seed, local_search=(algo == "MA"))
        sch = run_ea(inst, cfg, log_every=10**9).schedule
    sec = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    return sch, sec, peak


def main():
    sizes = [int(a) for a in sys.argv[1:]] or [8, 12, 16, 20]
    out = ROOT / "results/resource_profile"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"runs_{'_'.join(map(str, sizes))}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "algorithm", "seed", "seconds_traced", "peak_memory_mb",
                    "penalty", "feasible"])
        for n in sizes:
            inst = Instance.from_json(ROOT / f"data/instances/league_n{n}_s1.json")
            for algo in ["Berger", "Greedy", "Backtracking", "RandomSearch", "GA", "MA"]:
                seeds = SEEDS if algo in ("RandomSearch", "GA", "MA") else [0]
                for seed in seeds:
                    sch, sec, peak = one(inst, algo, seed)
                    ev = evaluate(inst, sch, True)
                    w.writerow([n, algo, seed, round(sec, 3), round(peak, 3),
                                round(ev.penalty, 4), ev.feasible])
                    f.flush()
                    print(n, algo, seed, round(sec, 2), round(peak, 2), flush=True)


if __name__ == "__main__":
    main()
