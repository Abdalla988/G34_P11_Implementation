"""Constructive methods: Berger-table baseline, greedy baseline and backtracking search.

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.

All three work on the same fixed pairing structure (circle method, identity team
labels and identity round order) and decide, round by round:
  - the home/away orientation of every leg-1 pair (leg 2 is the mirror), and
  - the time slot of every match.

Berger      : naive Berger table - the textbook circle-method orientation with slots
              filled in order. It ignores grounds, closures and rest entirely, so it is
              a naive reference point, not a serious competitor.
Greedy      : chronological greedy on the blackout-aware round order of level 1 below;
              picks the cheapest value for each match and never revisits a choice
              (hard violations are accepted when unavoidable).
Backtracking: two-level depth-first constraint search.
              Level 1 (round_order_search) assigns the n-1 base rounds to leg-1
              calendar positions so that no pair is blocked by venue blackouts in
              both orientations (MRV; the canonical order is tried first).
              Level 2 searches orientations and slots round by round. It uses
                * forward checking - after each assignment the remaining matches of
                  the round must still have at least one hard-feasible value,
                * MRV ordering     - the match with the fewest feasible values next,
                * cheapest-value-first ordering, and
                * branch-and-bound - a partial schedule is pruned when its
                  monotone soft cost (S1 + S2 + S4, which can only grow) already
                  reaches the best complete penalty found.
              Blackouts of the mirrored leg-2 match are checked when the leg-1
              orientation is chosen (look-ahead).
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field

import numpy as np

from .instance import Instance
from .schedule import Schedule, circle_method


class _State:
    """Incremental bookkeeping for round-by-round construction (plain Python for speed)."""

    def __init__(self, inst: Instance):
        self.inst = inst
        n = inst.n
        self.last_time = [None] * n
        self.last_home = [-1] * n
        self.cls = [[0] * n for _ in range(3)]
        self.venue_days: dict[tuple[int, int], int] = {}
        self.occ = [[0] * inst.S for _ in range(inst.R)]
        self.cost_mono = 0.0
        self.hard = 0
        # cached instance data as Python lists
        self.t = inst.slot_time.tolist()
        self.day = inst.slot_day.tolist()
        self.cl = inst.slot_class.tolist()
        self.cap = inst.slot_cap.tolist()
        self.hv = list(inst.home_venue)
        self.bo = inst.blackout.tolist()
        w = inst.weights
        self.w = (w.rest_deficit, w.rest_mismatch, w.slot_spread, w.breaks, w.hard)
        self.minr, self.comf = inst.min_rest_hours, inst.comfort_rest_hours
        self.tol = inst.mismatch_tolerance_hours

    def score(self, r, h, a, s):
        """(hard violations, monotone soft cost, change in slot-class spread)."""
        wd, wm, _, wb, _ = self.w
        t = self.t[r][s]
        v = self.hv[h]
        hard = 0
        if (v, self.day[r][s]) in self.venue_days:
            hard += 1
        if self.bo[v][r]:
            hard += 1
        if self.occ[r][s] >= self.cap[r]:
            hard += 1
        soft = 0.0
        lh, la = self.last_time[h], self.last_time[a]
        gh = ga = None
        if lh is not None:
            gh = t - lh
            if gh < self.minr:
                hard += 1
            if gh < self.comf:
                soft += wd * (self.comf - gh) / 24.0
        if la is not None:
            ga = t - la
            if ga < self.minr:
                hard += 1
            if ga < self.comf:
                soft += wd * (self.comf - ga) / 24.0
        if self.last_home[h] == 1:
            soft += wb
        if self.last_home[a] == 0:
            soft += wb
        if gh is not None and ga is not None:
            d = abs(gh - ga) - self.tol
            if d > 0:
                soft += wm * d / 24.0
        col = self.cls[self.cl[r][s]]
        before = max(col) - min(col)
        col[h] += 1
        col[a] += 1
        after = max(col) - min(col)
        col[h] -= 1
        col[a] -= 1
        return hard, soft, after - before

    def apply(self, r, h, a, s, hard, soft):
        vd = (self.hv[h], self.day[r][s])
        u = (r, h, a, s, self.last_time[h], self.last_time[a], self.last_home[h],
             self.last_home[a], vd, hard, soft)
        t = self.t[r][s]
        self.last_time[h] = self.last_time[a] = t
        self.last_home[h], self.last_home[a] = 1, 0
        c = self.cls[self.cl[r][s]]
        c[h] += 1
        c[a] += 1
        self.venue_days[vd] = self.venue_days.get(vd, 0) + 1
        self.occ[r][s] += 1
        self.cost_mono += soft + self.w[4] * hard
        self.hard += hard
        return u

    def revert(self, u):
        r, h, a, s, lth, lta, lhh, lha, vd, hard, soft = u
        self.last_time[h], self.last_time[a] = lth, lta
        self.last_home[h], self.last_home[a] = lhh, lha
        c = self.cls[self.cl[r][s]]
        c[h] -= 1
        c[a] -= 1
        k = self.venue_days[vd] - 1
        if k:
            self.venue_days[vd] = k
        else:
            del self.venue_days[vd]
        self.occ[r][s] -= 1
        self.cost_mono -= soft + self.w[4] * hard
        self.hard -= hard


def _empty(inst):
    R, M = inst.R, inst.M
    return Schedule(np.zeros((R, M), np.int64), np.zeros((R, M), np.int64),
                    np.zeros((R, M), np.int64))


def _values(inst, base, flip, r, m, order=None):
    """Candidate (home, away, slot, orientation) for match m of calendar round r."""
    k = inst.n - 1
    b, leg = (order[r % k] if order is not None else r % k), r // k
    p, q = (int(x) for x in base[b, m])
    orients = (0, 1) if leg == 0 else (int(flip[b, m]),)
    out = []
    for o in orients:
        h, a = (q, p) if o else (p, q)
        if leg == 1:
            h, a = a, h
        for sl in range(int(inst.n_slots[r])):
            out.append((h, a, sl, o))
    return out


def _pair_blocked(inst, k_pos, p, q):
    """Both orientations of pair (p, q) blocked when its base round is played at leg-1
    position k_pos (DRR): p at home in k_pos or q at home in the mirror, and vice versa."""
    bo, hv, n = inst.blackout, inst.home_venue, inst.n
    o1 = bo[hv[p], k_pos] or (inst.double_round_robin and bo[hv[q], k_pos + n - 1])
    o2 = bo[hv[q], k_pos] or (inst.double_round_robin and bo[hv[p], k_pos + n - 1])
    return bool(o1 and o2)


def round_order_search(inst: Instance, node_limit: int = 200_000):
    """Level-1 backtracking: assign base rounds to leg-1 calendar positions so that no
    pair is blocked in both orientations by venue blackouts (MRV on positions).
    Returns (order, nodes) or (None, nodes)."""
    base = circle_method(inst.n)
    k = inst.n - 1
    ok = np.array([[not any(_pair_blocked(inst, pos, int(p), int(q)) for p, q in base[b])
                    for pos in range(k)] for b in range(k)])     # ok[b, pos]
    order = [-1] * k
    used = [False] * k
    nodes = 0

    def solve(filled):
        nonlocal nodes
        if filled == k:
            return True
        # MRV: the open position with the fewest compatible unused base rounds
        best_pos, best_c = None, None
        for pos in range(k):
            if order[pos] == -1:
                c = [b for b in range(k) if not used[b] and ok[b, pos]]
                if best_c is None or len(c) < len(best_c):
                    best_pos, best_c = pos, c
                if not c:
                    return False
        # prefer identity (canonical order keeps breaks minimal) when it is allowed
        best_c.sort(key=lambda b: (b != best_pos, b))
        for b in best_c:
            nodes += 1
            if nodes > node_limit:
                return False
            order[best_pos], used[b] = b, True
            if solve(filled + 1):
                return True
            order[best_pos], used[b] = -1, False
        return False

    return (np.array(order) if solve(0) else None), nodes


def _mirror_blocked(inst, r, a):
    """Look-ahead: in leg 1 the away team hosts the mirrored match in round r + n - 1."""
    return (inst.double_round_robin and r < inst.n - 1
            and bool(inst.blackout[inst.home_venue[a], r + inst.n - 1]))


def berger_baseline(inst: Instance) -> Schedule:
    base = circle_method(inst.n)
    k = inst.n - 1
    s = _empty(inst)
    for r in range(inst.R):
        b, leg = r % k, r // k
        for m in range(inst.M):
            h, a = base[b, m]
            if leg == 1:
                h, a = a, h
            s.home[r, m], s.away[r, m] = h, a
            # fill slots in order, respecting capacity: slot = m // cap
            s.slot[r, m] = min(m // int(inst.slot_cap[r]), int(inst.n_slots[r]) - 1)
    return s


def greedy_baseline(inst: Instance) -> Schedule:
    """Chronological greedy: the same variables, round order (level 1 of the
    backtracking search) and value costs as backtracking, but it takes the cheapest
    value for each match and never revisits a choice. Hard violations are accepted
    when no violation-free value is left."""
    base = circle_method(inst.n)
    k = inst.n - 1
    order, _ = round_order_search(inst)
    if order is None:
        order = np.arange(k)
    flip = np.zeros((k, inst.M), dtype=bool)
    st = _State(inst)
    s = _empty(inst)
    wh, wsp = inst.weights.hard, inst.weights.slot_spread
    for r in range(inst.R):
        for m in range(inst.M):
            best = None
            for h, a, sl, o in _values(inst, base, flip, r, m, order):
                hard, soft, dsp = st.score(r, h, a, sl)
                hard_la = hard + int(_mirror_blocked(inst, r, a))
                cost = wh * hard_la + soft + wsp * dsp
                if best is None or cost < best[0]:
                    best = (cost, h, a, sl, o, hard, soft)
            _, h, a, sl, o, hard, soft = best
            if r < k:
                flip[int(order[r % k]), m] = bool(o)
            st.apply(r, h, a, sl, hard, soft)
            s.home[r, m], s.away[r, m], s.slot[r, m] = h, a, sl
    return s


@dataclass
class BacktrackResult:
    schedule: Schedule | None
    nodes: int
    backtracks: int
    solutions: int
    completed: bool          # whole tree explored (never happened in the experiments:
                             # the search is used as an anytime method)
    seconds: float
    first_solution_seconds: float | None
    improvements: list = field(default_factory=list)   # (seconds, nodes, penalty)
    round_order: list = field(default_factory=list)    # leg-1 order chosen by level 1
    order_nodes: int = 0


def backtracking_search(inst: Instance, node_limit: int = 500_000,
                        time_limit: float = 60.0, branch_and_bound: bool = True,
                        evaluate_fn=None, on_improve=None,
                        should_stop=None) -> BacktrackResult:
    """Two-level backtracking (see the module docstring).

    on_improve:  optional callback(seconds, nodes, penalty) called whenever a better
                 complete schedule is found (used by the GUI).
    should_stop: optional callable; when it returns True the search stops and
                 returns the best schedule found so far.
    """
    from .constraints import evaluate
    evaluate_fn = evaluate_fn or (lambda sch: evaluate(inst, sch))
    base = circle_method(inst.n)
    k = inst.n - 1
    t_start = time.perf_counter()
    order, order_nodes = round_order_search(inst)
    if order is None:                    # no blackout-compatible order: fall back
        order = np.arange(k)
    flip = np.zeros((k, inst.M), dtype=bool)
    st = _State(inst)
    cur = _empty(inst)
    wsp = inst.weights.slot_spread
    best = {"pen": float("inf"), "sched": None}
    stats = {"nodes": 0, "bt": 0, "sol": 0, "first": None, "stop": False, "imp": []}
    t0 = t_start

    def feasible_values(r, m):
        out = []
        for h, a, sl, o in _values(inst, base, flip, r, m, order):
            hard, soft, dsp = st.score(r, h, a, sl)
            if hard or _mirror_blocked(inst, r, a):
                continue
            out.append((soft + wsp * max(dsp, 0), h, a, sl, o, soft))
        return out

    def leaf():
        ev = evaluate_fn(cur)
        stats["sol"] += 1
        if stats["first"] is None:
            stats["first"] = time.perf_counter() - t0
        if ev.penalty < best["pen"]:
            best["pen"] = ev.penalty
            best["sched"] = cur.copy()
            stats["imp"].append((round(time.perf_counter() - t0, 4), stats["nodes"],
                                 ev.penalty))
            if on_improve is not None:
                on_improve(*stats["imp"][-1])
        if not branch_and_bound:
            stats["stop"] = True

    def solve(r, unassigned):
        if stats["stop"]:
            return
        if not unassigned:
            if r + 1 == inst.R:
                leaf()
            else:
                solve(r + 1, tuple(range(inst.M)))
            return
        # forward checking + MRV inside the round
        doms = []
        for m in unassigned:
            vals = feasible_values(r, m)
            if not vals:
                stats["bt"] += 1
                return
            doms.append((len(vals), m, vals))
        doms.sort(key=lambda x: (x[0], x[1]))
        _, m, vals = doms[0]
        rest = tuple(x for x in unassigned if x != m)
        vals.sort(key=lambda x: x[0])
        for _, h, a, sl, o, soft in vals:
            stats["nodes"] += 1
            if (stats["nodes"] >= node_limit or time.perf_counter() - t0 > time_limit
                    or (should_stop is not None and stats["nodes"] % 256 == 0
                        and should_stop())):
                stats["stop"] = True
                return
            if branch_and_bound and st.cost_mono + soft >= best["pen"]:
                continue
            bb = int(order[r % k])
            old = flip[bb, m]
            if r < k:
                flip[bb, m] = bool(o)
            u = st.apply(r, h, a, sl, 0, soft)
            cur.home[r, m], cur.away[r, m], cur.slot[r, m] = h, a, sl
            solve(r, rest)
            st.revert(u)
            flip[bb, m] = old
            if stats["stop"]:
                return
        stats["bt"] += 1

    sys.setrecursionlimit(max(20_000, inst.R * inst.M * 6))
    solve(0, tuple(range(inst.M)))
    return BacktrackResult(best["sched"], stats["nodes"], stats["bt"], stats["sol"],
                           completed=(not stats["stop"]) and branch_and_bound,
                           seconds=time.perf_counter() - t0,
                           first_solution_seconds=stats["first"],
                           improvements=stats["imp"], round_order=order.tolist(),
                           order_nodes=order_nodes)
