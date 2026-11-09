"""Careful timing of a full evaluation, a GA offspring and a delta evaluation.

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.

Replaces the single-pass measurement in results/conservative/cost_measurement.csv, which the
audit (B8) found noisy. Uses best-of-5 repeats (timeit-style minimum) of 1,000 calls each,
on the evaluator the algorithms actually use (check_structure=False). The delta timing
mixes single moves and two-match swaps in equal shares.
Output: results/conservative/cost_measurement_bestof5.csv
Usage:  PYTHONPATH=src python experiments/measure_costs.py
"""
from __future__ import annotations

import csv
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsched.constraints import Evaluator          # noqa: E402
from tsched.fastls import SlotState                # noqa: E402
from tsched.instance import Instance               # noqa: E402
from tsched.operators import crossover, mutate, repair, seeded   # noqa: E402
from tsched.schedule import Codec                  # noqa: E402

REPEATS, CALLS = 5, 1000


def best(fn):
    out = []
    for _ in range(REPEATS):
        t = time.perf_counter()
        for _ in range(CALLS):
            fn()
        out.append((time.perf_counter() - t) / CALLS)
    return min(out)


def main():
    rows = []
    for n in (8, 12, 16, 20):
        inst = Instance.from_json(ROOT / f"configs/instances/league_n{n}_s1.json")
        codec, rng, ev = Codec(inst), np.random.default_rng(0), Evaluator(inst)
        a, b = seeded(codec, rng), seeded(codec, rng)
        full = best(lambda: ev(codec.decode(a)))

        def offspring():
            c = crossover(a, b, rng, "ox")
            mutate(c, 0.02, rng)
            repair(c, codec, rng)
            ev(codec.decode(c))
        off = best(offspring)
        s = codec.decode(a)
        st = SlotState(inst, s, ev(s).penalty)

        def delta():
            r, m = int(rng.integers(inst.R)), int(rng.integers(inst.M))
            if rng.random() < 0.5:
                st.delta(r, [(m, int(rng.integers(inst.n_slots[r])))])
            else:
                m2 = int(rng.integers(inst.M))
                st.delta(r, [(m, st.slot[r][m2]), (m2, st.slot[r][m])])
        d = best(delta)
        rows.append({"n": n, "full_eval_us": round(full * 1e6, 1),
                     "ga_offspring_us": round(off * 1e6, 1), "delta_eval_us": round(d * 1e6, 1),
                     "full_over_delta": round(full / d, 2),
                     "offspring_over_delta": round(off / d, 2)})
        print(rows[-1], flush=True)
    out = ROOT / "results" / "conservative" / "cost_measurement_bestof5.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, "|", platform.platform())


if __name__ == "__main__":
    main()
