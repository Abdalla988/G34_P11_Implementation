"""E1 - main comparison: Berger, Greedy, Backtracking, RandomSearch, GA and MA.

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.

Design
- Instances: configs/instances/league_n{8,12,16,20}_s{1,2}.json (8 instances).
- Equal evaluation-unit budget per instance size for RandomSearch, GA and MA
  (full evaluations + delta evaluations / 15; the 1/15 charge is uncertain, see
  src/tsched/evolution.py and experiments E4/E5):
  n=8: 10k, n=12: 20k, n=16: 30k, n=20: 40k units. Runs are reproducible bit-for-bit.
- Backtracking is not evaluation-based; it gets a wall-clock limit of
  n=8: 4 s, n=12: 8 s, n=16: 12 s, n=20: 16 s. This is less than the GA's run time at
  16-20 teams and more than the MA's; it was not binding (last improvement within 3.2 s).
- Stochastic methods (RandomSearch, GA, MA): 15 seeds per instance = 30 runs per size.
- Deterministic methods (Berger, Greedy, Backtracking): one run per instance.
- Two worker processes (the machine has 2 cores), so every run gets one core.
Outputs: results/main_comparison/runs.csv, histories.jsonl, environment.json
Usage:  PYTHONPATH=src python experiments/run_main.py [--quick]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsched.constraints import evaluate                      # noqa: E402
from tsched.constructive import (backtracking_search, berger_baseline,  # noqa: E402
                                 greedy_baseline)
from tsched.evolution import EAConfig, random_search, run_ea  # noqa: E402
from tsched.instance import Instance                          # noqa: E402

BUDGET = {8: 4.0, 12: 8.0, 16: 12.0, 20: 16.0}          # seconds, backtracking only
UNITS = {8: 10_000, 12: 20_000, 16: 30_000, 20: 40_000}  # evaluation units, EAs
SIZES = [8, 12, 16, 20]
INSTANCE_SEEDS = [1, 2]
SEEDS = list(range(1, 16))
OUT = ROOT / "results" / "main_comparison"


def task(args):
    algo, n, iseed, seed, T = args
    inst = Instance.from_json(ROOT / f"configs/instances/league_n{n}_s{iseed}.json")
    t0 = time.perf_counter()
    hist = None
    extra = {}
    if algo == "Berger":
        sch = berger_baseline(inst)
    elif algo == "Greedy":
        sch = greedy_baseline(inst)
    elif algo == "Backtracking":
        r = backtracking_search(inst, node_limit=10**9, time_limit=T)
        sch = r.schedule
        hist = [{"seconds": a, "nodes": b, "best_penalty": c} for a, b, c in r.improvements]
        extra = {"nodes": r.nodes, "backtracks": r.backtracks, "solutions": r.solutions,
                 "completed": r.completed, "first_solution_seconds": r.first_solution_seconds}
    elif algo == "RandomSearch":
        r = random_search(inst, max_evaluations=UNITS[n], seed=seed)
        sch, hist = r.schedule, r.history
        extra = {"evaluations": r.evaluations}
    else:
        cfg = EAConfig(max_evaluations=UNITS[n], seed=seed, local_search=(algo == "MA"))
        r = run_ea(inst, cfg)
        sch, hist = r.schedule, r.history
        extra = {"evaluations": r.evaluations, "delta_evaluations": r.delta_evaluations,
                 "units": round(r.units, 1),
                 "generations": r.generations, "ls_calls": r.ls_calls,
                 "ls_improvements": r.ls_improvements}
    secs = time.perf_counter() - t0
    ev = evaluate(inst, sch, check_structure=True)
    row = {"algorithm": algo, "n": n, "instance_seed": iseed, "seed": seed,
           "budget_s": T if algo == "Backtracking" else None,
           "budget_units": UNITS.get(n) if algo in ("RandomSearch", "GA", "MA") else None,
           "seconds": round(secs, 6)}
    row.update(extra)
    row.update(ev.as_dict())
    return row, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny smoke run")
    ap.add_argument("--replace", nargs="+", default=None,
                    help="re-run only these deterministic methods (Berger, Greedy) and replace "
                         "their rows in an existing runs.csv; histories are left unchanged")
    a = ap.parse_args()
    if a.replace:
        return replace_rows(a.replace)
    sizes, seeds = (SIZES, SEEDS) if not a.quick else ([8], [1, 2])
    budget = BUDGET if not a.quick else {8: 1.0}
    if a.quick:
        UNITS[8] = 800
    out = OUT if not a.quick else OUT.parent / "main_comparison_quick"
    out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for n in sizes:
        for iseed in INSTANCE_SEEDS:
            T = budget[n]
            for algo in ("Berger", "Greedy", "Backtracking"):
                tasks.append((algo, n, iseed, 0, T))
            for seed in seeds:
                for algo in ("RandomSearch", "GA", "MA"):
                    tasks.append((algo, n, iseed, seed, T))
    # longest first so the two workers finish together
    tasks.sort(key=lambda t: -t[4])
    env = {"python": sys.version, "platform": platform.platform(),
           "processor": platform.processor(), "cpu_count": os.cpu_count(),
           "workers": 2, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "budget_seconds_backtracking": budget, "budget_units": UNITS,
           "delta_cost": "1/15", "seeds": seeds, "instance_seeds": INSTANCE_SEEDS,
           "n_tasks": len(tasks)}
    try:
        import numpy, scipy
        env.update({"numpy": numpy.__version__, "scipy": scipy.__version__})
        env["cpu_model"] = next((l.split(":", 1)[1].strip() for l in
                                 open("/proc/cpuinfo") if l.startswith("model name")), "")
    except Exception:
        pass
    (out / "environment.json").write_text(json.dumps(env, indent=2))
    rows = []
    with Pool(2) as pool, open(out / "histories.jsonl", "w") as hf:
        for i, (row, hist) in enumerate(pool.imap_unordered(task, tasks), 1):
            rows.append(row)
            hf.write(json.dumps({"algorithm": row["algorithm"], "n": row["n"],
                                 "instance_seed": row["instance_seed"],
                                 "seed": row["seed"], "history": hist}) + "\n")
            if i % 10 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} done", flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in rows[0], k))
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["n"], r["instance_seed"], r["algorithm"],
                                             r["seed"])):
            w.writerow(r)
    env["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "environment.json").write_text(json.dumps(env, indent=2))
    print("wrote", out / "runs.csv")


def replace_rows(methods):
    """Re-run deterministic methods after a baseline change (see methodology notes)."""
    path = OUT / "runs.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0].keys())
    keep = [r for r in rows if r["algorithm"] not in methods]
    new = []
    for m in methods:
        assert m in ("Berger", "Greedy"), "only cheap deterministic methods can be replaced"
        for n in SIZES:
            for iseed in INSTANCE_SEEDS:
                row, _ = task((m, n, iseed, 0, BUDGET[n]))
                new.append({k: row.get(k, "") for k in fields})
    rows = keep + new
    rows.sort(key=lambda r: (int(r["n"]), int(r["instance_seed"]), r["algorithm"], int(r["seed"])))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("replaced", methods, "rows in", path)


if __name__ == "__main__":
    main()
