# Group 34 demonstration preparation

Load data/instances/league_n12_s1.json on the Problem tab. Run GA with tournament selection. Open Schedule and point out one fixture, its round, home team and kick-off slot. Run MA on the same league with the same seed and evaluation budget. Compare hard violations first, then penalties. Keep the live demonstration at 20 teams or fewer.

**What is one individual?** One chromosome describes an entire season. It stores a team permutation, a round permutation, home/away flip bits and kick-off slots. The decoder constructs the mirrored return fixtures. See Chromosome and Codec in src/tsched/schedule.py.

**What happens in one GA generation?** The algorithm keeps elite schedules, selects two parents, crosses them with the configured probability, mutates the child, applies repair if enabled and evaluates the result. A lower penalty is better. See run_ea in src/tsched/evolution.py.

**What does MA add?** For selected offspring, it searches nearby kick-off slot assignments using changes in penalty, then tries home/away flips using full evaluations. Accepted improvements become part of the child and can pass to later generations. See slot_local_search in fastls.py and orientation_descent in evolution.py.

**Why use special crossover?** A team or round must occur exactly once in its permutation. Order crossover (OX) copies a slice from one parent and fills gaps in the other parent's order, skipping used values. Partially mapped crossover (PMX) uses a mapping to resolve duplicates. Flip and slot rows are inherited whole from either parent. See crossover, ox and pmx in src/tsched/operators.py.

**What does mutation change?** Each gene has a chance to change. A selected team or round position swaps with another position, a flip bit toggles home and away, and a selected slot swaps with another match in the same round. That last move preserves the number of matches in each slot. See mutate in operators.py.

**How do the five methods choose parents?** See Selector.pick, wheel_probabilities and sus_pool in src/tsched/selection.py.

| GUI/CLI method | Answer to give |
|---|---|
| Tournament (tournament) | Draw distinct candidates at random and choose the lowest penalty among them. The default tournament has three candidates. |
| Roulette (roulette) | Give each schedule a weight equal to the worst penalty minus its penalty, plus a small positive value. Lower penalties get larger slices. Spin for each parent. |
| Sigma-scaled roulette (roulette_sigma) | Scale weights using the population mean and standard deviation. A schedule at the mean gets weight one. Better schedules get more, and negative weights are clipped to zero. |
| Rank roulette (roulette_rank) | Sort by penalty and give better ranks larger slices. The gap between two penalty values does not set the size of the slices. |
| Stochastic universal sampling (sus) | Use ordinary roulette weights. One random starting position and evenly spaced pointers select a pool of parents, which is shuffled before pairing. |

**Does repair guarantee a feasible schedule?** Repair tries to move matches into slots with spare capacity and avoid same-day ground clashes. A full round can leave a clash unresolved. Check the hard violations in the result. See repair in operators.py.

**Why compare budgets and report time separately?** The solver counts full evaluations plus a configurable fraction for each local change it scores. The default charge is 1/15. Equal units can take different amounts of time. The report also tests other charges.

**What happens at 24 or 32 teams?** The scalability results show that the GA and MA do not reliably find feasible schedules at those sizes within the tested budget. Describe this as a budget limit observed in the experiments.
