"""E5 - the other side of the delta-cost bracket (tuned MA only).

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.

E4 charged a delta evaluation 1/4 of a full evaluation, the cost ratio against the bare
evaluator, which is the harshest view for the MA. The audit also noted the opposite bias:
units ignore the GA's per-offspring cost of crossover, mutation and repair. Measured
against the full cost of producing one GA offspring, a delta evaluation costs 1/28 to
1/63 (results/conservative/cost_measurement_bestof5.csv, best-of-5 timing). E5 re-runs the tuned MA with
delta_cost = 1/40, so E4 and E5 bracket the comparison from both sides. Both are reported
in full. (The script was written while E4 was still running; its docstring was edited
after E4 finished, so the file itself cannot prove the order.)
Output: results/accounting_upper/runs.csv
Usage:  PYTHONPATH=src python experiments/run_accounting_upper.py
"""
from __future__ import annotations

import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsched.evolution import EAConfig, run_ea   # noqa: E402
from tsched.instance import Instance            # noqa: E402

OUT = ROOT / "results" / "accounting_upper"
UNITS = {8: 10_000, 12: 20_000, 16: 30_000, 20: 40_000}
SIZES, INSTANCE_SEEDS, SEEDS = [8, 12, 16, 20], [1, 2], list(range(1, 16))
DELTA_COST = 1 / 40


def task(a):
    rate, n, iseed, seed = a
    inst = Instance.from_json(ROOT / f"configs/instances/league_n{n}_s{iseed}.json")
    r = run_ea(inst, EAConfig(max_evaluations=UNITS[n], seed=seed, mutation_rate=rate,
                              local_search=True, delta_cost=DELTA_COST))
    row = {"algorithm": "MA-tuned-dc40", "mutation_rate": rate, "delta_cost": DELTA_COST,
           "n": n, "instance_seed": iseed, "seed": seed, "budget_units": UNITS[n],
           "seconds": round(r.seconds, 3), "units": round(r.units, 1),
           "evaluations": r.evaluations, "delta_evaluations": r.delta_evaluations,
           "generations": r.generations}
    row.update(r.evaluation.as_dict())
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rate = json.loads((ROOT / "results/tuned_comparison/chosen.json").read_text())["MA"]["mutation_rate"]
    tasks = sorted([(rate, n, i, s) for n in SIZES for i in INSTANCE_SEEDS for s in SEEDS],
                   key=lambda t: -t[1])
    rows = []
    with Pool(2) as pool:
        for k, row in enumerate(pool.imap_unordered(task, tasks), 1):
            rows.append(row)
            if k % 20 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)}", flush=True)
    rows.sort(key=lambda r: (r["n"], r["instance_seed"], r["seed"]))
    with open(OUT / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", OUT / "runs.csv")


if __name__ == "__main__":
    main()
