# GUI test log

Date: 2026-12-09 12:47
Environment: Linux 6.18.44-fc-v1422, Python 3.12.3, Tk 8.6, NumPy 1.26.4, Matplotlib 3.6.3
Result: 47 of 47 steps passed

| ID | Tab | Step | Expected | Actual | Result |
|---|---|---|---|---|---|
| T01 | Run | Press Run before any league exists | Error 'No league yet'; no run starts | No league yet | PASS |
| T02 | Problem | Generate with number of teams = '7' (odd number) | Error message naming the field; no league created | The number of teams must be even. For an odd league, add a bye team. | PASS |
| T03 | Problem | Generate with number of teams = 'abc' (not a number) | Error message naming the field; no league created | 'Number of teams' must be a number, not 'abc'. | PASS |
| T04 | Problem | Generate with number of teams = '2' (below range) | Error message naming the field; no league created | 'Number of teams' must be between 4 and 24 (got 2). | PASS |
| T05 | Problem | Generate with number of teams = '40' (above range) | Error message naming the field; no league created | 'Number of teams' must be between 4 and 24 (got 40). | PASS |
| T06 | Problem | Generate with closure rate 0.9 (out of range) | Error message; no league created | 'Ground closure rate' must be between 0 and 0.2 (got 0.9). | PASS |
| T07 | Problem | Generate league with 8 teams, seed 1 | League of 8 teams, 14 rounds; both tables filled | 8 teams, 14 rounds listed | PASS |
| T08 | Problem | Save this league (.json) | JSON file written | 1498 bytes | PASS |
| T09 | Problem | Load instance file (the file just saved) | The 8-team league is restored | 8 teams loaded | PASS |
| T10 | Problem | Load a file that is not an instance | Error 'Cannot load instance'; league unchanged | Cannot load instance | PASS |
| T11 | Problem | Load data/instances/league_n8_s1.json | League league_n8_s1 loaded | league_n8_s1 | PASS |
| T12 | Run | Run with Budget = 'ten' (invalid) | Error message naming 'Budget'; no run starts | 'Budget' must be a number, not 'ten'. | PASS |
| T13 | Run | Run with Population size = '1' (invalid) | Error message naming 'Population size'; no run starts | 'Population size' must be between 4 and 500 (got 1). | PASS |
| T14 | Run | Run with Mutation rate = '1.5' (invalid) | Error message naming 'Mutation rate'; no run starts | 'Mutation rate' must be between 0 and 1 (got 1.5). | PASS |
| T15 | Run | Run with Crossover rate = '-0.1' (invalid) | Error message naming 'Crossover rate'; no run starts | 'Crossover rate' must be between 0 and 1 (got -0.1). | PASS |
| T16 | Run | Run with Local-search probability = '2' (invalid) | Error message naming 'Local-search probability'; no run starts | 'Local-search probability' must be between 0 and 1 (got 2.0). | PASS |
| T17 | Run | Run with Random seed = 'x' (invalid) | Error message naming 'Random seed'; no run starts | 'Random seed' must be a number, not 'x'. | PASS |
| T18 | Run | Run with Time limit = '0' (invalid) | Error message naming 'Time limit'; no run starts | 'Time limit' must be between 0.1 and 300 (got 0.0). | PASS |
| T19 | Run | Run Memetic algorithm (MA) on league_n8_s1 | Run finishes; metrics panel filled; schedule structurally valid | penalty 24.27, feasible True, 0.91 s | PASS |
| T20 | Run | Run Genetic algorithm (GA) on league_n8_s1 | Run finishes; metrics panel filled; schedule structurally valid | penalty 37.40, feasible True, 4.55 s | PASS |
| T21 | Run | Run Backtracking search on league_n8_s1 | Run finishes; metrics panel filled; schedule structurally valid | penalty 35.50, feasible True, 1.00 s | PASS |
| T22 | Run | Run Random search on league_n8_s1 | Run finishes; metrics panel filled; schedule structurally valid | penalty 49.02, feasible True, 3.59 s | PASS |
| T23 | Run | Run Greedy constructor on league_n8_s1 | Run finishes; metrics panel filled; schedule structurally valid | penalty 1039.38, feasible False, 0.00 s | PASS |
| T24 | Run | Run Baseline schedule (Berger table) on league_n8_s1 | Run finishes; metrics panel filled; schedule structurally valid | penalty 6050.31, feasible False, 0.00 s | PASS |
| T25 | Run | GA with parent selection = tournament | Run finishes with a structurally valid schedule | penalty 37.40 | PASS |
| T26 | Run | GA with parent selection = roulette | Run finishes with a structurally valid schedule | penalty 34.19 | PASS |
| T27 | Run | GA with parent selection = roulette_sigma | Run finishes with a structurally valid schedule | penalty 43.40 | PASS |
| T28 | Run | GA with parent selection = roulette_rank | Run finishes with a structurally valid schedule | penalty 46.23 | PASS |
| T29 | Run | GA with parent selection = sus | Run finishes with a structurally valid schedule | penalty 43.44 | PASS |
| T30 | Run | GA with permutation crossover = pmx | Run finishes | penalty 30.90 | PASS |
| T31 | Run | Run the GA twice with the same seed (5) | Identical penalty in both runs | 31.6042 and 31.6042 | PASS |
| T32 | Run | Tick 'Measure peak memory' and run the GA | Metrics panel shows 'Peak memory' | 0.62 MB | PASS |
| T33 | Run | While a run is in progress | Run button disabled, Stop button enabled, curve has points | Run=disabled, Stop=normal, 55 points | PASS |
| T34 | Run | Press Run while a run is in progress | Warning 'Still running' | Still running | PASS |
| T35 | Run | Press Stop during a long run (budget 200,000) | Run ends early and keeps the best schedule so far | stopped after 0.6 s, penalty 30.56 | PASS |
| T36 | Run | Export schedule (.csv) | CSV with header + 56 matches (8 teams) | 57 lines | PASS |
| T37 | Run | Export summary (.json) | Valid JSON with algorithm, parameters and evaluation | keys: instance, algorithm, seconds, memory_mb, parameters | PASS |
| T38 | Schedule | Open the Schedule tab after an MA run | Table lists all 56 matches; title shows the penalty | 56 rows | PASS |
| T39 | Schedule | Filter 'Show' = Team C | Only the 14 matches of Team C are listed | 14 rows | PASS |
| T40 | Schedule | Open calendar in browser (.html) | HTML file written and handed to the browser | 9567 bytes | PASS |
| T41 | Schedule | Show the baseline schedule (has hard violations) | Violating matches are marked red with the rule name | 9 rows marked, 6 hard violations | PASS |
| T42 | Compare | Run comparison with only one algorithm ticked | Error 'Nothing to compare' | Nothing to compare | PASS |
| T43 | Compare | Runs per algorithm = 0 | Error message naming the field | 'Runs per algorithm' must be between 1 and 30 (got 0). | PASS |
| T44 | Compare | Export table before any comparison | Info 'Nothing to export' | Nothing to export | PASS |
| T45 | Compare | Run comparison: six algorithms, 3 runs each | Table has six rows; three charts drawn; no error | MA 25.1, GA 35.0, Backtracking 35.5, Random search 45.8, Greedy 1039.4, Baseline 6050.3 | PASS |
| T46 | Compare | Export table (.csv) | CSV with header + six rows | 7 lines | PASS |
| T47 | Compare | Export chart (.png) | PNG file written | 175079 bytes | PASS |
