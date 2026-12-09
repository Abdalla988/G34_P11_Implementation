# Sports Tournament Scheduler

Group 34 · Project 11 · Logic and Artificial Intelligence (26CSCI05I)

Build and compare mirrored double round-robin schedules with a Python desktop app. The scheduler places fixtures on a dated calendar and scores them against venue sharing, ground closures, kick-off capacity and rest requirements.

[Quick start](#quick-start) · [Algorithms](#algorithms) · [Experiment results](#experiment-results) · [User manual](UserManual.pdf) · [Team](#project-team)

## Desktop app

![Tournament Scheduler comparison tab showing algorithm results](evidence/screenshots/07_compare_tab.png)

| Tab | What you can do |
|---|---|
| [Problem](evidence/screenshots/01_problem_tab.png) | Generate a seeded league or load a saved instance. |
| [Run](evidence/screenshots/02_run_tab_ma_finished.png) | Pick an algorithm, adjust its settings and monitor the run. |
| [Schedule](evidence/screenshots/05_schedule_tab.png) | Browse fixtures and inspect [constraint violations](evidence/screenshots/06_schedule_tab_violations.png). |
| [Compare](evidence/screenshots/07_compare_tab.png) | Run multiple algorithms on the same league and compare their results. |

See a [sample schedule CSV](evidence/gui_test_outputs/schedule.csv), [comparison chart](evidence/gui_test_outputs/comparison.png) or [run summary](evidence/gui_test_outputs/summary.json).

## Quick start

Use Python 3.11 or newer with Tkinter available. Run these commands from the repository root in PowerShell on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/main.py
```

On macOS or Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/main.py
```

For a first run, load [the 12-team sample](data/instances/league_n12_s1.json) in the **Problem** tab. Choose **GA** and start the run. Open **Schedule** to inspect the fixture list, then use **Compare** to run GA and MA on the same league.

## Algorithms

| Method | Approach |
|---|---|
| Berger | Round-robin baseline based on a Berger table. |
| Greedy | Constructs a schedule incrementally. |
| Backtracking | Searches schedules by revisiting earlier choices when needed. |
| Random search | Samples candidate schedules within an evaluation budget. |
| Genetic algorithm (GA) | Evolves a population using parent selection, crossover and mutation. |
| Memetic algorithm (MA) | Adds local search to improve selected offspring during evolution. |

The GA and MA support tournament selection, roulette, sigma-scaled roulette, rank roulette and stochastic universal sampling. See [parent selection](src/tsched/selection.py), [crossover and mutation](src/tsched/operators.py) and [local search](src/tsched/fastls.py).

## Experiment results

The main comparison used 30 runs per algorithm per league size. Lower median penalty is better. Feasible runs have zero hard violations.

| Teams | GA feasible | MA feasible | GA median penalty | MA median penalty |
|---:|---:|---:|---:|---:|
| 8 | 30/30 | 30/30 | 25.70 | 23.03 |
| 12 | 30/30 | 30/30 | 83.23 | 54.70 |
| 16 | 29/30 | 30/30 | 186.89 | 100.39 |
| 20 | 29/30 | 30/30 | 360.30 | 213.50 |

See the [full results table](results/analysis/main_summary.csv), [raw runs](results/main_comparison/runs.csv) and [larger-league scalability data](results/scalability/runs.csv).

## Repository map

| Location | Contents |
|---|---|
| [src/](src/) | Desktop and CLI entry points, schedule decoding, constraint evaluation and search algorithms |
| [configs/](configs/) | Default GA and MA settings |
| [data/instances/](data/instances/) | Ready-to-run instances for 8, 12, 16 and 20 teams |
| [experiments/](experiments/) | Scripts for the eight experiments and their analysis |
| [results/](results/) | Raw run data and aggregate tables |
| [tests/](tests/) | Unit suite and automated GUI checks |
| [evidence/](evidence/) | Screenshots, test logs, sample exports and verification records |

[View the architecture diagram](evidence/architecture.png).

## Command line

    python src/main.py cli instance --n 12 --seed 1 --out data/instances/league_n12_s1.json
    python src/main.py cli run --instance data/instances/league_n12_s1.json --algo ma --seed 3 --out results/runs/demo_ma
    python src/main.py cli validate --instance data/instances/league_n12_s1.json --schedule results/runs/demo_ma/schedule.csv

`--algo` accepts berger, greedy, backtracking, random, ga or ma. `--selection` accepts
tournament (default), roulette, roulette_sigma, roulette_rank or sus.

## Verification

Run the unit suite with `python -m pytest` from an environment with the project dependencies installed. The archived Linux results recorded [91 unit tests passing](evidence/unit_test_log.txt) and [47 GUI checks passing](evidence/gui_test_log.md). See the [Windows compatibility record](evidence/WINDOWS_COMPATIBILITY.md) for platform details.

## Reproducing the experiments

    python experiments/run_main.py              E1  main comparison (about 45 min on 2 cores)
    python experiments/run_params.py            E2  parameter study
    python experiments/run_tuned.py             E3  tuning and tuned GA against tuned MA
    python experiments/run_conservative.py      E4  delta evaluations charged 1/4
    python experiments/run_accounting_upper.py  E5  delta evaluations charged 1/40
    python experiments/profile_resources.py     E6  peak memory
    python experiments/scalability_probe.py     E7  24 to 40 teams
    python experiments/run_selection.py         E8  tournament against four roulette-wheel selections
    python experiments/analyse.py               statistics in results/analysis

GA, MA and random-search penalties repeat exactly from their seeds because budgets are
counted in evaluation units. Run times depend on the machine.

## Project team

Group 34 members are Abdelrahman Waheed (team leader), Abdalla Hassan, Abdelrahman Amr, Ali Amr and Malak Waleed.

The project used generative AI. See Appendix D of the Phase 2 report.
