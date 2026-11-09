"""E3 - tuned GA versus tuned MA (added after the parameter study).

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.

Why: the parameter study (E2) showed that the GA's default mutation rate (0.02) was far
from its best setting, so E1 compared a tuned MA design against an under-tuned GA.
E3 removes that bias:
  Step 1 (tuning): mutation rate for GA and MA chosen on a SEPARATE tuning instance
         (league_n12_s3, not used for testing), 8 seeds per value, by median penalty.
  Step 2 (test): GA and MA, each with its own tuned mutation rate, on the eight E1
         instances with the E1 budgets and seeds (15 seeds per instance).
Outputs: results/tuned_comparison/{tuning.csv, chosen.json, runs.csv, histories.jsonl}
Usage:  PYTHONPATH=src python experiments/run_tuned.py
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

from tsched.evolution import EAConfig, run_ea   # noqa: E402
from tsched.instance import Instance, make_instance   # noqa: E402

OUT = ROOT / "results" / "tuned_comparison"
TUNE_INSTANCE = ROOT / "configs" / "instances" / "tuning_league_n12_s3.json"
RATES = [0.002, 0.005, 0.01, 0.02]
TUNE_SEEDS = list(range(101, 109))
UNITS = {8: 10_000, 12: 20_000, 16: 30_000, 20: 40_000}
SIZES, INSTANCE_SEEDS, SEEDS = [8, 12, 16, 20], [1, 2], list(range(1, 16))


def tune_task(a):
    algo, rate, seed = a
    inst = Instance.from_json(TUNE_INSTANCE)
    r = run_ea(inst, EAConfig(max_evaluations=20_000, seed=seed, mutation_rate=rate,
                              local_search=(algo == "MA")))
    return {"algorithm": algo, "mutation_rate": rate, "seed": seed,
            "penalty": r.evaluation.penalty, "feasible": r.evaluation.feasible,
            "seconds": round(r.seconds, 3)}


def test_task(a):
    algo, rate, n, iseed, seed = a
    inst = Instance.from_json(ROOT / f"configs/instances/league_n{n}_s{iseed}.json")
    r = run_ea(inst, EAConfig(max_evaluations=UNITS[n], seed=seed, mutation_rate=rate,
                              local_search=(algo == "MA")))
    row = {"algorithm": algo + "-tuned", "mutation_rate": rate, "n": n,
           "instance_seed": iseed, "seed": seed, "budget_units": UNITS[n],
           "seconds": round(r.seconds, 3), "units": round(r.units, 1),
           "evaluations": r.evaluations, "delta_evaluations": r.delta_evaluations,
           "generations": r.generations}
    row.update(r.evaluation.as_dict())
    return row, r.history


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not TUNE_INSTANCE.exists():
        make_instance(12, seed=3).to_json(TUNE_INSTANCE)
    t0 = time.time()
    with Pool(2) as pool:
        tune = list(pool.imap_unordered(tune_task, [(a, r, s) for a in ("GA", "MA")
                                                    for r in RATES for s in TUNE_SEEDS]))
    tune.sort(key=lambda x: (x["algorithm"], x["mutation_rate"], x["seed"]))
    with open(OUT / "tuning.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tune[0].keys()))
        w.writeheader()
        w.writerows(tune)
    chosen = {}
    for algo in ("GA", "MA"):
        med = {r: float(np.median([x["penalty"] for x in tune
                                   if x["algorithm"] == algo and x["mutation_rate"] == r]))
               for r in RATES}
        chosen[algo] = {"mutation_rate": min(med, key=med.get), "median_by_rate": med}
    (OUT / "chosen.json").write_text(json.dumps(chosen, indent=2))
    print("chosen", json.dumps(chosen), f"({time.time() - t0:.0f}s)", flush=True)

    tasks = [(a, chosen[a]["mutation_rate"], n, i, s) for n in SIZES for i in INSTANCE_SEEDS
             for s in SEEDS for a in ("GA", "MA")]
    tasks.sort(key=lambda t: -t[2])
    rows = []
    with Pool(2) as pool, open(OUT / "histories.jsonl", "w") as hf:
        for k, (row, hist) in enumerate(pool.imap_unordered(test_task, tasks), 1):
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
    print("wrote", OUT / "runs.csv", f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
