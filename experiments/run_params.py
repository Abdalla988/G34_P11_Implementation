"""E2 - parameter study and MA ablation (one factor at a time around the defaults).

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.

Instance: configs/instances/league_n12_s1.json, budget 20,000 evaluation units,
10 seeds per configuration. Each configuration changes exactly one setting of the
default GA or MA (configs/ga_default.toml, configs/ma_default.toml).
Output: results/parameter_study/runs.csv
Usage:  PYTHONPATH=src python experiments/run_params.py
"""
from __future__ import annotations

import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsched.evolution import EAConfig, run_ea   # noqa: E402
from tsched.instance import Instance            # noqa: E402

INSTANCE = ROOT / "configs/instances/league_n12_s1.json"
UNITS = 20_000
SEEDS = list(range(1, 11))
# (group, label, overrides)
CONFIGS = [
    ("GA", "GA default", {}),
    ("GA", "population 30", {"population_size": 30}),
    ("GA", "population 120", {"population_size": 120}),
    ("GA", "mutation 0.005", {"mutation_rate": 0.005}),
    ("GA", "mutation 0.08", {"mutation_rate": 0.08}),
    ("GA", "crossover rate 0.6", {"crossover_rate": 0.6}),
    ("GA", "PMX instead of OX", {"perm_crossover": "pmx"}),
    ("GA", "no seeding (random init)", {"seed_fraction": 0.0}),
    ("GA", "half seeded", {"seed_fraction": 0.5}),
    ("GA", "no repair", {"use_repair": False}),
    ("MA", "MA default", {"local_search": True}),
    ("MA", "LS probability 0.1", {"local_search": True, "ls_prob": 0.1}),
    ("MA", "LS probability 1.0", {"local_search": True, "ls_prob": 1.0}),
    ("MA", "LS steps 20", {"local_search": True, "ls_steps": 20}),
    ("MA", "LS steps 150", {"local_search": True, "ls_steps": 150}),
    ("MA", "slot meme only", {"local_search": True, "ls_flip_tries": 0}),
    ("MA", "orientation meme only", {"local_search": True, "ls_steps": 0}),
]


def task(args):
    group, label, over, seed = args
    inst = Instance.from_json(INSTANCE)
    cfg = EAConfig(max_evaluations=UNITS, seed=seed, **over)
    t0 = time.perf_counter()
    r = run_ea(inst, cfg)
    row = {"group": group, "config": label, "seed": seed,
           "overrides": ";".join(f"{k}={v}" for k, v in over.items()) or "-",
           "seconds": round(time.perf_counter() - t0, 3), "units": round(r.units, 1),
           "evaluations": r.evaluations, "delta_evaluations": r.delta_evaluations,
           "generations": r.generations}
    row.update(r.evaluation.as_dict())
    return row


def main():
    out = ROOT / "results" / "parameter_study"
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(g, l, o, s) for g, l, o in CONFIGS for s in SEEDS]
    rows = []
    with Pool(2) as pool:
        for i, row in enumerate(pool.imap_unordered(task, tasks), 1):
            rows.append(row)
            if i % 20 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)}", flush=True)
    order = {l: i for i, (_, l, _) in enumerate(CONFIGS)}
    rows.sort(key=lambda r: (order[r["config"]], r["seed"]))
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out / "runs.csv")


if __name__ == "__main__":
    main()
