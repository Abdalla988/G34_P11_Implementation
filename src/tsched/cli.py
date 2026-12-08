"""Command-line interface.

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.

Examples (from the project root, with src on PYTHONPATH or after `pip install -e .`):
  python -m tsched instance --n 12 --seed 1 --out data/instances/league_n12_s1.json
  python -m tsched run --instance data/instances/league_n12_s1.json --algo ma \\
         --config configs/ma_default.toml --seed 3 --out results/runs/demo_ma
  python -m tsched validate --instance data/instances/league_n12_s1.json \\
         --schedule results/runs/demo_ma/schedule.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tomllib
from dataclasses import fields
from pathlib import Path

from .constraints import HARD_KEYS, SOFT_KEYS, evaluate
from .constructive import backtracking_search, berger_baseline, greedy_baseline
from .evolution import EAConfig, random_search, run_ea
from .instance import Instance, make_instance
from .report_io import (calendar_html, read_schedule_csv, team_view_html,
                        write_schedule_csv)

ALGOS = ["berger", "greedy", "backtracking", "random", "ga", "ma"]


def _load_instance(a) -> Instance:
    if a.instance:
        return Instance.from_json(a.instance)
    return make_instance(a.n, seed=a.instance_seed)


def _ea_config(a) -> EAConfig:
    cfg = EAConfig()
    if a.config:
        data = tomllib.loads(Path(a.config).read_text())
        names = {f.name for f in fields(EAConfig)}
        for k, v in data.get("ea", data).items():
            if k in names:
                setattr(cfg, k, v)
    cfg.seed = a.seed
    if a.time_limit is not None:
        cfg.time_limit = a.time_limit
    if a.units is not None:
        cfg.max_evaluations = a.units
    if getattr(a, "selection", None):
        cfg.selection = a.selection
    if a.algo == "ma":
        cfg.local_search = True
    elif a.algo == "ga":
        cfg.local_search = False
    return cfg


def _print_eval(ev, label: str):
    print(f"\n{label}")
    print(f"  penalty {ev.penalty:.3f}   feasible {ev.feasible}")
    print("  hard  " + "  ".join(f"{k}={getattr(ev, k)}" for k in HARD_KEYS))
    print("  soft  " + "  ".join(f"{k}={getattr(ev, k):.2f}" for k in SOFT_KEYS))
    print(f"  rest  mean={ev.mean_rest_hours:.1f}h  min={ev.min_rest_hours:.1f}h  "
          f"team spread={ev.rest_spread_hours:.1f}h")


def cmd_instance(a):
    inst = make_instance(a.n, seed=a.seed, blackout_rate=a.blackout_rate)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    inst.to_json(a.out)
    print(f"wrote {a.out}: {inst.n} teams, {inst.R} rounds, {len(inst.venues)} grounds, "
          f"{len(inst.blackouts)} blackouts")


def cmd_run(a):
    inst = _load_instance(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"instance {inst.name}: {inst.n} teams, {inst.R} rounds | algorithm {a.algo}")
    summary = {"algorithm": a.algo, "instance": inst.name, "seed": a.seed}
    history = None
    if a.algo == "berger":
        sch = berger_baseline(inst)
    elif a.algo == "greedy":
        sch = greedy_baseline(inst)
    elif a.algo == "backtracking":
        res = backtracking_search(inst, node_limit=a.node_limit,
                                  time_limit=a.time_limit or 30.0)
        if res.schedule is None:
            print("no feasible schedule found within the limits")
            sys.exit(2)
        sch = res.schedule
        summary.update({"nodes": res.nodes, "backtracks": res.backtracks,
                        "solutions": res.solutions, "completed": res.completed,
                        "seconds": round(res.seconds, 3),
                        "first_solution_seconds": res.first_solution_seconds})
        history = [{"seconds": t, "nodes": nd, "best_penalty": p}
                   for t, nd, p in res.improvements]
    elif a.algo == "random":
        res = random_search(inst, max_evaluations=a.units or 20_000, seed=a.seed)
        sch, history = res.schedule, res.history
        summary.update(res.summary())
    else:
        cfg = _ea_config(a)
        print("config " + json.dumps({k: getattr(cfg, k) for k in
                                       ("population_size", "max_evaluations", "time_limit",
                                        "mutation_rate", "crossover_rate", "perm_crossover",
                                        "seed_fraction", "local_search", "ls_prob")}))
        res = run_ea(inst, cfg, log_every=1)
        sch, history = res.schedule, res.history
        summary.update(res.summary())
        summary["config"] = res.config
        step = max(1, len(history) // 8)
        shown = history[::step]
        if shown[-1] is not history[-1]:
            shown.append(history[-1])
        for h in shown:
            print(f"  gen {h['generation']:>5}  units {h.get('units', h['evaluations']):>9}  "
                  f"t {h['seconds']:>7.2f}s  best {h['best_penalty']:>10.2f}  "
                  f"hard {h['best_hard']}")
    ev = evaluate(inst, sch, check_structure=True)
    summary["evaluation"] = ev.as_dict()
    _print_eval(ev, "final schedule")
    write_schedule_csv(inst, sch, out / "schedule.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    if history:
        with open(out / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)
    (out / "calendar.html").write_text(calendar_html(inst, sch, f"{a.algo.upper()} schedule", ev))
    (out / "teams.html").write_text(team_view_html(inst, sch, f"{a.algo.upper()} team view"))
    print(f"\nwrote {out}/schedule.csv, summary.json, calendar.html, teams.html"
          + (", history.csv" if history else ""))


def cmd_validate(a):
    inst = _load_instance(a)
    sch = read_schedule_csv(inst, a.schedule)
    ev = evaluate(inst, sch, check_structure=True)
    _print_eval(ev, f"validation of {a.schedule}")
    sys.exit(0 if ev.feasible else 1)


def main(argv=None):
    p = argparse.ArgumentParser(prog="tsched",
                                description="Sports tournament scheduling with GA and MA "
                                            "(AI-generated educational reference)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("instance", help="generate a reproducible league instance")
    pi.add_argument("--n", type=int, required=True)
    pi.add_argument("--seed", type=int, default=0)
    pi.add_argument("--blackout-rate", type=float, default=0.04)
    pi.add_argument("--out", required=True)
    pi.set_defaults(func=cmd_instance)

    for name, fn, hlp in (("run", cmd_run, "run one algorithm"),
                          ("validate", cmd_validate, "check a schedule CSV")):
        q = sub.add_parser(name, help=hlp)
        q.add_argument("--instance", help="instance JSON (otherwise --n is used)")
        q.add_argument("--n", type=int, default=12)
        q.add_argument("--instance-seed", type=int, default=1)
        if name == "run":
            q.add_argument("--algo", choices=ALGOS, required=True)
            q.add_argument("--config", help="TOML file with EAConfig fields")
            q.add_argument("--seed", type=int, default=0)
            q.add_argument("--time-limit", type=float, default=None,
                           help="wall-clock cap (backtracking limit, optional for EAs)")
            q.add_argument("--selection", default=None,
                           choices=["tournament", "roulette", "roulette_sigma", "roulette_rank", "sus"],
                           help="parent selection method of the GA and MA")
            q.add_argument("--units", type=float, default=None,
                           help="EA/random-search budget in evaluation units")
            q.add_argument("--node-limit", type=int, default=2_000_000)
            q.add_argument("--out", required=True)
        else:
            q.add_argument("--schedule", required=True)
        q.set_defaults(func=fn)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
