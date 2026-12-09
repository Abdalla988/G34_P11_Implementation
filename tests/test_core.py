"""Unit tests for the reference implementation.

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.
Run from the project root:  python -m pytest -q
"""
import itertools

import numpy as np
import pytest

from tsched.constraints import evaluate, structural_violations
from tsched.constructive import (backtracking_search, berger_baseline, greedy_baseline)
from tsched.evolution import EAConfig, random_search, run_ea
from tsched.fastls import SlotState, slot_local_search
from tsched.instance import Instance, Weights, make_instance
from tsched.operators import crossover, mutate, ox, pmx, repair, seeded
from tsched.schedule import Codec, Schedule, circle_method


# ---------------------------------------------------------------- structure
@pytest.mark.parametrize("n", [4, 6, 8, 10, 12, 20])
def test_circle_method_is_a_one_factorisation(n):
    base = circle_method(n)
    assert base.shape == (n - 1, n // 2, 2)
    seen = set()
    for b in range(n - 1):
        teams = base[b].ravel()
        assert sorted(teams.tolist()) == list(range(n))     # each team once per round
        for h, a in base[b]:
            seen.add(frozenset((int(h), int(a))))
    assert len(seen) == n * (n - 1) // 2                     # every pair exactly once


@pytest.mark.parametrize("n", [6, 8, 12])
def test_canonical_breaks_equal_3n_minus_6(n):
    inst = make_instance(n, seed=0)
    ev = evaluate(inst, berger_baseline(inst))
    assert ev.S4_breaks == 3 * n - 6


@pytest.mark.parametrize("seed", range(5))
def test_any_chromosome_decodes_to_complete_drr(seed):
    inst = make_instance(10, seed=seed)
    codec = Codec(inst)
    c = codec.random(np.random.default_rng(seed))
    s = codec.decode(c)
    assert structural_violations(inst, s) == (0, 0)


def test_structural_check_detects_missing_and_clashing_matches():
    inst = make_instance(6, seed=0)
    s = berger_baseline(inst)
    s.away[0, 0] = s.home[0, 1]          # team now plays twice in round 0
    h1, h2 = structural_violations(inst, s)
    assert h2 > 0 and h1 > 0


# ---------------------------------------------------------------- penalties
def _tiny():
    """Hand-checkable 4-team double round-robin."""
    return make_instance(4, seed=0, shared_pairs=1, blackout_rate=0.0)


def test_venue_conflict_same_day_counts():
    inst = _tiny()
    s = berger_baseline(inst)
    # find a round where both sharing teams host and put both on the same day
    sharing = [t for t in range(4) if inst.home_venue[t] == 0]
    for r in range(inst.R):
        hosts = [m for m in range(inst.M) if s.home[r, m] in sharing]
        if len(hosts) == 2:
            s.slot[r, hosts[0]] = 0
            s.slot[r, hosts[1]] = 2          # same day (Sat), within capacity 1 per slot
            break
    else:
        pytest.skip("no round with both sharing teams at home")
    ev = evaluate(inst, s)
    assert ev.H3_venue_conflict >= 1


def test_slot_capacity_violation_counted():
    inst = make_instance(8, seed=0, blackout_rate=0.0)
    s = berger_baseline(inst)
    s.slot[0, :] = 0                      # 4 matches in one slot, capacity is 1
    ev = evaluate(inst, s)
    assert ev.H6_slot_capacity >= 3


def test_min_rest_and_deficit_by_hand():
    inst = make_instance(4, seed=0, shared_pairs=0, blackout_rate=0.0)
    s = berger_baseline(inst)
    # round 2 is a weekend round, round 3 is the first midweek round (Tuesday)
    assert inst.round_template[3] == "midweek"
    s.slot[2, :] = [4, 5]                 # Sun 17:30 and Sun 20:00
    s.slot[3, :] = [0, 1]                 # Tue 19:00 and Tue 21:00
    ev = evaluate(inst, s)
    # gaps 49.5 h, 51 h, 47.5 h, 49 h depending on pairing; at least one < 48 h
    tt = {}
    for r in (2, 3):
        for m in range(2):
            for t in (s.home[r, m], s.away[r, m]):
                tt.setdefault(int(t), []).append(float(inst.slot_time[r, s.slot[r, m]]))
    gaps = [b - a for a, b in tt.values()]
    assert ev.H5_min_rest >= sum(g < 48 for g in gaps)
    assert ev.S1_rest_deficit_days > 0


def test_penalty_is_weighted_sum():
    inst = make_instance(8, seed=3)
    ev = evaluate(inst, greedy_baseline(inst))
    w = inst.weights
    expect = (w.hard * ev.hard_total + w.rest_deficit * ev.S1_rest_deficit_days
              + w.rest_mismatch * ev.S2_rest_mismatch_days + w.slot_spread * ev.S3_slot_spread
              + w.breaks * ev.S4_breaks)
    assert ev.penalty == pytest.approx(expect)


# ---------------------------------------------------------------- operators
@pytest.mark.parametrize("op", [ox, pmx])
@pytest.mark.parametrize("seed", range(20))
def test_permutation_crossovers_return_permutations(op, seed):
    rng = np.random.default_rng(seed)
    p1, p2 = rng.permutation(11), rng.permutation(11)
    child = op(p1, p2, rng)
    assert sorted(child.tolist()) == list(range(11))


def test_crossover_and_mutation_keep_validity():
    inst = make_instance(12, seed=1)
    codec = Codec(inst)
    rng = np.random.default_rng(0)
    for _ in range(30):
        a, b = codec.random(rng), codec.random(rng)
        c = crossover(a, b, rng, "pmx")
        mutate(c, 0.1, rng)
        assert sorted(c.team_perm.tolist()) == list(range(inst.n))
        assert sorted(c.round_order.tolist()) == list(range(inst.n - 1))
        assert (c.slots >= 0).all() and (c.slots < inst.n_slots[:, None]).all()
        assert structural_violations(inst, codec.decode(c)) == (0, 0)


def test_repair_removes_capacity_violations():
    inst = make_instance(12, seed=2)
    codec = Codec(inst)
    rng = np.random.default_rng(1)
    c = codec.random(rng)
    c.slots[:] = 0
    before = evaluate(inst, codec.decode(c)).H6_slot_capacity
    repair(c, codec, rng)
    after = evaluate(inst, codec.decode(c))
    assert before > 0 and after.H6_slot_capacity == 0


def test_repair_never_increases_ground_clashes_or_overflow():
    """Repair is best effort: it must never make H3 + H6 worse (it may leave H3 > 0)."""
    for n in (8, 12, 16):
        inst = make_instance(n, seed=3)
        codec = Codec(inst)
        rng = np.random.default_rng(n)
        for _ in range(40):
            c = codec.random(rng)
            before = evaluate(inst, codec.decode(c))
            repair(c, codec, rng)
            after = evaluate(inst, codec.decode(c))
            assert after.H3_venue_conflict + after.H6_slot_capacity <= \
                before.H3_venue_conflict + before.H6_slot_capacity


def test_greedy_uses_blackout_aware_round_order():
    from tsched.constructive import round_order_search
    for n, s in ((16, 1), (20, 1)):
        inst = make_instance(n, seed=s)
        order, _ = round_order_search(inst)
        assert order is not None
        ev = evaluate(inst, greedy_baseline(inst), True)
        assert ev.H1_completeness == 0 and ev.H2_team_clash == 0


# ---------------------------------------------------------------- delta evaluation
@pytest.mark.parametrize("n", [6, 12, 20])
def test_delta_evaluation_matches_full_evaluation(n):
    inst = make_instance(n, seed=4)
    codec = Codec(inst)
    rng = np.random.default_rng(n)
    c = seeded(codec, rng)
    s = codec.decode(c)
    st = SlotState(inst, s, evaluate(inst, s).penalty)
    for _ in range(300):
        r, m = int(rng.integers(inst.R)), int(rng.integers(inst.M))
        if rng.random() < 0.5:
            ch = [(m, int(rng.integers(inst.n_slots[r])))]
        else:
            m2 = int(rng.integers(inst.M))
            ch = [(m, st.slot[r][m2]), (m2, st.slot[r][m])] if m2 != m else [(m, st.slot[r][m])]
        st.apply(r, ch, st.delta(r, ch))
    s.slot = st.slots_array()
    assert st.penalty == pytest.approx(evaluate(inst, s).penalty, abs=1e-6)


def test_slot_local_search_never_worsens():
    inst = make_instance(12, seed=5)
    codec = Codec(inst)
    rng = np.random.default_rng(2)
    for _ in range(5):
        c = seeded(codec, rng)
        s = codec.decode(c)
        p0 = evaluate(inst, s).penalty
        slots, p1, _, _ = slot_local_search(inst, s, p0, rng, max_steps=100)
        s.slot = slots
        assert p1 <= p0 + 1e-9
        assert evaluate(inst, s).penalty == pytest.approx(p1)


# ---------------------------------------------------------------- algorithms
def test_backtracking_finds_feasible_schedule_quickly():
    inst = make_instance(10, seed=1)
    res = backtracking_search(inst, node_limit=50_000, time_limit=10)
    assert res.schedule is not None
    assert evaluate(inst, res.schedule, True).hard_total == 0


def test_backtracking_never_worse_than_greedy_on_small_instance():
    inst = make_instance(4, seed=0, blackout_rate=0.0)
    res = backtracking_search(inst, node_limit=200_000, time_limit=20)
    assert res.schedule is not None
    # branch-and-bound keeps the best leaf found, which can never be worse than greedy here
    assert evaluate(inst, res.schedule).penalty <= evaluate(inst, greedy_baseline(inst)).penalty


@pytest.mark.parametrize("ls", [False, True])
def test_ea_is_reproducible_with_fixed_seed_and_evaluation_budget(ls):
    inst = make_instance(8, seed=1)
    cfg = EAConfig(population_size=20, max_evaluations=600, time_limit=None,
                   local_search=ls, seed=7)
    a, b = run_ea(inst, cfg), run_ea(inst, cfg)
    assert a.evaluation.penalty == b.evaluation.penalty
    assert np.array_equal(a.schedule.slot, b.schedule.slot)


def test_ma_differs_from_ga_by_local_search_only():
    inst = make_instance(8, seed=1)
    ga = run_ea(inst, EAConfig(population_size=20, max_evaluations=800, time_limit=None, seed=3))
    ma = run_ea(inst, EAConfig(population_size=20, max_evaluations=800, time_limit=None,
                               local_search=True, ls_prob=1.0, seed=3))
    assert ga.ls_calls == 0 and ga.delta_evaluations == 0
    assert ma.ls_calls > 0 and ma.delta_evaluations > 0


def test_elitism_keeps_best_penalty_monotone():
    inst = make_instance(8, seed=2)
    r = run_ea(inst, EAConfig(population_size=20, max_evaluations=1500, time_limit=None, seed=1))
    best = [h["best_penalty"] for h in r.history]
    assert all(b2 <= b1 + 1e-9 for b1, b2 in zip(best, best[1:]))


def test_random_search_respects_budget():
    inst = make_instance(8, seed=0)
    r = random_search(inst, time_limit=None, max_evaluations=300, seed=0)
    assert r.evaluations == 300


def test_instance_json_round_trip(tmp_path):
    inst = make_instance(8, seed=9)
    p = tmp_path / "inst.json"
    inst.to_json(p)
    inst2 = Instance.from_json(p)
    s = greedy_baseline(inst)
    assert evaluate(inst, s).penalty == pytest.approx(evaluate(inst2, s).penalty)


@pytest.mark.parametrize("n,seed", [(n, s) for n in (8, 12, 16, 20) for s in (1, 2, 3)])
def test_generator_never_closes_a_ground_in_both_mirrored_rounds(n, seed):
    from tsched.instance import mirrored_blackout_pairs
    assert mirrored_blackout_pairs(make_instance(n, seed=seed)) == []


# ---------------------------------------------------------------- parent selection
def test_wheel_probabilities_sum_to_one_and_favour_low_penalty():
    from tsched.selection import wheel_probabilities
    pen = np.array([10.0, 20.0, 40.0, 1030.0])
    for method in ("roulette", "roulette_sigma", "roulette_rank", "sus"):
        p = wheel_probabilities(pen, method)
        assert abs(p.sum() - 1.0) < 1e-12
        assert p[0] >= p[1] >= p[2] >= p[3]
        assert p[0] > p[3]


def test_rank_roulette_matches_hand_calculation():
    from tsched.selection import wheel_probabilities
    # mu = 4, s = 2: p = 2 r / (mu (mu - 1)) = r / 6 for ranks 0..3
    p = wheel_probabilities(np.array([5.0, 7.0, 9.0, 11.0]), "roulette_rank", pressure=2.0)
    assert np.allclose(p, [3 / 6, 2 / 6, 1 / 6, 0.0])


def test_sus_gives_expected_copies():
    from tsched.selection import sus_pool
    probs = np.array([0.5, 0.25, 0.25])
    counts = np.bincount(sus_pool(probs, 8, np.random.default_rng(0)), minlength=3)
    assert list(counts) == [4, 2, 2]          # SUS: copies within one of n * p_i


def test_every_selection_method_runs_and_is_reproducible():
    from tsched.selection import METHODS
    inst = make_instance(8, seed=1)
    for method in METHODS:
        a = run_ea(inst, EAConfig(max_evaluations=600, seed=4, selection=method))
        b = run_ea(inst, EAConfig(max_evaluations=600, seed=4, selection=method))
        assert a.evaluation.penalty == b.evaluation.penalty
        assert a.evaluation.H1_completeness == 0 and a.evaluation.H2_team_clash == 0
