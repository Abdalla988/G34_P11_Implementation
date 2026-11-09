"""Schedule tables and calendar views for representative runs.

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.

To avoid cherry-picking, the MA and GA schedules shown are the runs with the MEDIAN
final penalty among the 15 seeds of that instance in results/main_comparison/runs.csv.
They are re-run from their seed (runs are reproducible bit-for-bit with unit budgets)
and the re-run penalty is checked against the recorded one.
Usage: PYTHONPATH=src python experiments/make_schedule_views.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsched.constraints import evaluate                      # noqa: E402
from tsched.constructive import backtracking_search, berger_baseline   # noqa: E402
from tsched.evolution import EAConfig, run_ea                 # noqa: E402
from tsched.instance import Instance                          # noqa: E402
from tsched.report_io import (calendar_html, html_to_png, team_view_html,  # noqa: E402
                              write_schedule_csv)

UNITS = {8: 10_000, 12: 20_000, 16: 30_000, 20: 40_000}
OUT = ROOT / "results" / "schedules"
SHOTS = ROOT / "screenshots" / "tournament_schedules"


def median_seed(runs, algo, n, iseed):
    d = runs[(runs.algorithm == algo) & (runs.n == n) & (runs.instance_seed == iseed)]
    d = d.sort_values("penalty").reset_index(drop=True)
    row = d.iloc[(len(d) - 1) // 2]
    return int(row.seed), float(row.penalty)


def save(inst, sch, name, title, note):
    ev = evaluate(inst, sch, True)
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    write_schedule_csv(inst, sch, d / "schedule.csv")
    src = f"results/schedules/{name}/schedule.csv"
    (d / "calendar.html").write_text(calendar_html(inst, sch, title, ev, note, source=src))
    (d / "teams.html").write_text(team_view_html(inst, sch, title + " - team view", source=src))
    (d / "evaluation.json").write_text(json.dumps(ev.as_dict(), indent=2))
    html_to_png(d / "calendar.html", SHOTS / f"{name}_calendar.png", width=1500)
    html_to_png(d / "teams.html", SHOTS / f"{name}_team_view.png", width=1500)
    print(name, "penalty", round(ev.penalty, 3), "hard", ev.hard_total)
    return ev


def main():
    runs = pd.read_csv(ROOT / "results/main_comparison/runs.csv")
    SHOTS.mkdir(parents=True, exist_ok=True)
    n, iseed = 12, 1
    inst = Instance.from_json(ROOT / f"configs/instances/league_n{n}_s{iseed}.json")
    record = {}
    for algo in ("MA", "GA"):
        seed, recorded = median_seed(runs, algo, n, iseed)
        r = run_ea(inst, EAConfig(max_evaluations=UNITS[n], seed=seed,
                                  local_search=(algo == "MA")))
        ev = save(inst, r.schedule, f"{algo.lower()}_n{n}_s{iseed}_median",
                  f"{algo} schedule (median of 15 runs, seed {seed})",
                  f"Budget {UNITS[n]:,} evaluation units.")
        assert abs(ev.penalty - recorded) < 1e-6, (algo, ev.penalty, recorded)
        record[algo] = {"seed": seed, "penalty": ev.penalty, "recorded": recorded}
        # convergence history of this exact run, for the report
        pd.DataFrame(r.history).to_csv(OUT / f"{algo.lower()}_n{n}_s{iseed}_median" /
                                       "history.csv", index=False)
    ev = save(inst, berger_baseline(inst), f"berger_n{n}_s{iseed}", "Berger-table baseline",
              "Hand method: circle-method pairings, slots filled in order.")
    record["Berger"] = {"penalty": ev.penalty}
    bt = backtracking_search(inst, node_limit=10**9, time_limit=8.0)
    ev = save(inst, bt.schedule, f"backtracking_n{n}_s{iseed}",
              "Backtracking schedule (8 s limit)", f"{bt.nodes:,} nodes explored.")
    record["Backtracking"] = {"penalty": ev.penalty, "nodes": bt.nodes}
    (OUT / "selection.json").write_text(json.dumps(record, indent=2))
    # copy the MA calendar to figures/ for the report
    shutil.copy(SHOTS / f"ma_n{n}_s{iseed}_median_calendar.png", ROOT / "figures" /
                "fig_ma_calendar_n12.png")
    shutil.copy(SHOTS / f"ma_n{n}_s{iseed}_median_team_view.png", ROOT / "figures" /
                "fig_ma_team_view_n12.png")
    shutil.copy(SHOTS / f"berger_n{n}_s{iseed}_calendar.png", ROOT / "figures" /
                "fig_berger_calendar_n12.png")


if __name__ == "__main__":
    main()
