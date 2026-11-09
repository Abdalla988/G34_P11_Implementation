"""E4 - robustness of the GA-versus-MA result to the cost charged for a delta evaluation.

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.

Why: E1 and E3 charged one delta evaluation as 1/15 of a full evaluation. The independent
audit found that this ratio had been measured with the structural check switched on,
whereas the algorithms evaluate without it. Re-measured on the evaluator actually used
(results/conservative/cost_measurement.csv), one delta evaluation costs about 1/4 to 1/8 of a
full evaluation (about 1/5 in the careful best-of-5 measurement,
results/conservative/cost_measurement_bestof5.csv; the single-pass cost_measurement.csv
written by this script is noisy). Measured against the full cost of producing a GA
offspring (crossover, mutation, repair and evaluation), it costs 1/28 to 1/63.
E4 re-runs the MA (default and tuned) charging each delta evaluation 1/4 of a full
evaluation, near the harsh end of the measured range, on the same instances, budgets and
seeds. The GA uses no delta evaluations, so its E1 and E3 runs are unaffected.
Outputs: results/conservative/{cost_measurement.csv, runs.csv, histories.jsonl}
Usage:  PYTHONPATH=src python experiments/run_conservative.py
"""
from __future__ import annotations

import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsched.constraints import Evaluator          # noqa: E402
from tsched.evolution import EAConfig, run_ea      # noqa: E402
from tsched.fastls import SlotState                # noqa: E402
from tsched.instance import Instance               # noqa: E402
from tsched.operators import crossover, mutate, repair, seeded   # noqa: E402
from tsched.schedule import Codec                  # noqa: E402

OUT = ROOT / "results" / "conservative"
UNITS = {8: 10_000, 12: 20_000, 16: 30_000, 20: 40_000}
SIZES, INSTANCE_SEEDS, SEEDS = [8, 12, 16, 20], [1, 2], list(range(1, 16))
DELTA_COST = 0.25


def measure_costs():
    rows = []
    for n in SIZES:
        inst = Instance.from_json(ROOT / f"configs/instances/league_n{n}_s1.json")
        codec, rng, ev = Codec(inst), np.random.default_rng(0), Evaluator(inst)
        a, b = seeded(codec, rng), seeded(codec, rng)
        k = 1500
        t = time.perf_counter()
        for _ in range(k):
            ev(codec.decode(a))
        full = (time.perf_counter() - t) / k
        t = time.perf_counter()
        for _ in range(k):
            c = crossover(a, b, rng, "ox")
            mutate(c, 0.02, rng)
            repair(c, codec, rng)
            ev(codec.decode(c))
        off = (time.perf_counter() - t) / k
        s = codec.decode(a)
        st = SlotState(inst, s, ev(s).penalty)
        t = time.perf_counter()
        for _ in range(5000):
            r, m = int(rng.integers(inst.R)), int(rng.integers(inst.M))
            st.delta(r, [(m, int(rng.integers(inst.n_slots[r])))])
        d = (time.perf_counter() - t) / 5000
        rows.append({"n": n, "full_eval_us": round(full * 1e6, 1),
                     "ga_offspring_us": round(off * 1e6, 1), "delta_eval_us": round(d * 1e6, 1),
                     "full_over_delta": round(full / d, 2), "offspring_over_delta": round(off / d, 2)})
    return rows


def task(a):
    label, rate, n, iseed, seed = a
    inst = Instance.from_json(ROOT / f"configs/instances/league_n{n}_s{iseed}.json")
    r = run_ea(inst, EAConfig(max_evaluations=UNITS[n], seed=seed, mutation_rate=rate,
                              local_search=True, delta_cost=DELTA_COST))
    row = {"algorithm": label, "mutation_rate": rate, "delta_cost": DELTA_COST, "n": n,
           "instance_seed": iseed, "seed": seed, "budget_units": UNITS[n],
           "seconds": round(r.seconds, 3), "units": round(r.units, 1),
           "evaluations": r.evaluations, "delta_evaluations": r.delta_evaluations,
           "generations": r.generations}
    row.update(r.evaluation.as_dict())
    return row, r.history


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cost = measure_costs()
    with open(OUT / "cost_measurement.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cost[0].keys()))
        w.writeheader()
        w.writerows(cost)
    print("costs", cost, flush=True)
    tuned = json.loads((ROOT / "results/tuned_comparison/chosen.json").read_text())
    variants = [("MA-default-dc4", 0.02), ("MA-tuned-dc4", tuned["MA"]["mutation_rate"])]
    tasks = [(l, r, n, i, s) for n in SIZES for i in INSTANCE_SEEDS for s in SEEDS
             for l, r in variants]
    tasks.sort(key=lambda t: -t[2])
    rows = []
    with Pool(2) as pool, open(OUT / "histories.jsonl", "w") as hf:
        for k, (row, hist) in enumerate(pool.imap_unordered(task, tasks), 1):
            rows.append(row)
            hf.write(json.dumps({"algorithm": row["algorithm"], "n": row["n"],
                                 "instance_seed": row["instance_seed"], "seed": row["seed"],
                                 "history": hist}) + "\n")
            if k % 20 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)}", flush=True)
    rows.sort(key=lambda r: (r["n"], r["instance_seed"], r["algorithm"], r["seed"]))
    with open(OUT / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", OUT / "runs.csv")


if __name__ == "__main__":
    main()
