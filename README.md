# G34_P11 Sports Tournament Scheduling with a Genetic and a Memetic Algorithm

Module 26CSCI05I Logic and Artificial Intelligence, Fall 2026, Group 34, Project 11.

The application schedules a mirrored double round-robin league on a dated calendar
(shared grounds, ground closures, kick-off slots with capacities, minimum rest) and
compares six methods on the same evaluator: a baseline schedule (Berger table), a greedy
constructor, backtracking search, random search, a genetic algorithm (GA) and a memetic
algorithm (MA).

Provenance: the code in this package was generated with Claude (Anthropic). See
AI_PROVENANCE.md and Appendix D of the Phase 2 report.

## Install

Python 3.11 or newer is required.

    python -m venv .venv
    .venv\Scripts\activate            (Windows)      source .venv/bin/activate   (Linux, macOS)
    pip install -r requirements.txt

## Run the application

    python src/main.py

In VS Code: open this folder (File > Open Folder), select the Python interpreter of the
virtual environment, open src/main.py and press Run (the triangle at the top right) or F5.
The Tkinter window opens on its own.

1. Problem tab: enter the number of teams and a seed and press "Generate league"
   (or load one of the files in data/instances).
2. Run tab: choose an algorithm, adjust the parameters and press "Run".
3. Schedule tab: browse the calendar of the last run.
4. Compare tab: tick the algorithms and press "Run comparison".

UserManual.pdf describes every control. A demonstration run on 12 teams takes 5 to 10
seconds for the GA or the MA; all default runs finish in well under five minutes.

## Command line

    python src/main.py cli instance --n 12 --seed 1 --out data/instances/league_n12_s1.json
    python src/main.py cli run --instance data/instances/league_n12_s1.json --algo ma --seed 3 --out results/runs/demo_ma
    python src/main.py cli validate --instance data/instances/league_n12_s1.json --schedule results/runs/demo_ma/schedule.csv

`--algo` accepts berger, greedy, backtracking, random, ga or ma. `--selection` accepts
tournament (default), roulette, roulette_sigma, roulette_rank or sus.

## Tests

    python -m pytest            (91 unit tests)

## Folders

| Folder | Contents |
|---|---|
| src/main.py | Entry point (GUI, or `cli` for the command line) |
| src/tsched/ | One module per part: instance, schedule, constraints, operators (crossover, mutation), selection (tournament and roulette wheels), evolution (GA, MA, random search), fastls (MA local search), constructive (baseline, greedy, backtracking), gui, cli, report_io |
| data/instances/ | The eight test leagues (8, 12, 16, 20 teams, seeds 1 and 2) and the tuning league, as JSON |
| configs/ | Default GA and MA settings (TOML) for the command line |
| experiments/ | Scripts that produced the results of the report (E1 to E7) |
| results/ | Raw run tables (CSV) and analysis tables of the report |
| tests/ | Unit tests |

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
