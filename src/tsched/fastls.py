"""Delta-evaluated local search on time slots (the 'meme' of the memetic algorithm).

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.

A slot move (one match to another slot) or slot swap (two matches of a round exchange
slots) only changes the kick-off times of two or four teams in one round r. Every
penalty term that can change is therefore local:
  - rest gaps of the affected teams ending at r and starting at r (H5, S1),
  - opponent rest mismatch of matches in rounds r and r+1 that involve those teams (S2),
  - same-day ground use and slot occupancy in round r (H3, H6),
  - slot-class exposure of the affected teams (S3, recomputed from a small count table).
Blackouts (H4), breaks (S4) and completeness (H1, H2) cannot change under slot moves.
The delta of a move is local_after - local_before, computed in plain Python. The test
tests/test_core.py::test_delta_evaluation_matches_full_evaluation checks that applying moves keeps the running penalty equal to a
full re-evaluation.
"""
from __future__ import annotations

import numpy as np

from .instance import Instance
from .schedule import Schedule


class SlotState:
    def __init__(self, inst: Instance, sch: Schedule, penalty: float):
        self.inst = inst
        self.R, self.M, self.n = sch.home.shape[0], sch.home.shape[1], inst.n
        self.home = sch.home.tolist()
        self.away = sch.away.tolist()
        self.slot = sch.slot.tolist()
        self.st = inst.slot_time.tolist()
        self.sd = inst.slot_day.tolist()
        self.sc = inst.slot_class.tolist()
        self.cap = inst.slot_cap.tolist()
        self.nsl = inst.n_slots.tolist()
        self.hv = list(inst.home_venue)
        w = inst.weights
        self.wh, self.wd, self.wm, self.ws = w.hard, w.rest_deficit, w.rest_mismatch, w.slot_spread
        self.minr, self.comf, self.tol = (inst.min_rest_hours, inst.comfort_rest_hours,
                                          inst.mismatch_tolerance_hours)
        n, R = self.n, self.R
        self.T = [[0.0] * R for _ in range(n)]          # kick-off time per team and round
        self.mi = [[0] * R for _ in range(n)]           # match index per team and round
        self.cls = [[0, 0, 0] for _ in range(n)]
        for r in range(R):
            for m in range(self.M):
                h, a, s = self.home[r][m], self.away[r][m], self.slot[r][m]
                t = self.st[r][s]
                self.T[h][r] = self.T[a][r] = t
                self.mi[h][r] = self.mi[a][r] = m
                c = self.sc[r][s]
                self.cls[h][c] += 1
                self.cls[a][c] += 1
        self.penalty = penalty

    # ---------------- local terms ----------------
    def _spread(self):
        tot = 0
        for c in range(3):
            col = [x[c] for x in self.cls]
            tot += max(col) - min(col)
        return tot

    def _local(self, r, teams):
        T, R = self.T, self.R
        pen = 0.0
        # rest gaps touching round r
        for t in teams:
            for g0 in (r - 1, r):
                if 0 <= g0 < R - 1:
                    g = T[t][g0 + 1] - T[t][g0]
                    if g < self.minr:
                        pen += self.wh
                    if g < self.comf:
                        pen += self.wd * (self.comf - g) / 24.0
        # mismatch of matches in rounds r and r+1 involving the teams
        seen = set()
        for t in teams:
            for rr in (r, r + 1):
                if 1 <= rr < R:
                    m = self.mi[t][rr]
                    if (rr, m) in seen:
                        continue
                    seen.add((rr, m))
                    h, a = self.home[rr][m], self.away[rr][m]
                    d = abs((T[h][rr] - T[h][rr - 1]) - (T[a][rr] - T[a][rr - 1])) - self.tol
                    if d > 0:
                        pen += self.wm * d / 24.0
        # venue-day and capacity in round r
        used = {}
        occ = {}
        h3 = h6 = 0
        for m in range(self.M):
            s = self.slot[r][m]
            key = (self.hv[self.home[r][m]], self.sd[r][s])
            if key in used:
                h3 += 1
            used[key] = 1
            occ[s] = occ.get(s, 0) + 1
        for s, k in occ.items():
            if k > self.cap[r]:
                h6 += k - self.cap[r]
        pen += self.wh * (h3 + h6)
        return pen

    def _set(self, r, m, s):
        old = self.slot[r][m]
        h, a = self.home[r][m], self.away[r][m]
        co, cn = self.sc[r][old], self.sc[r][s]
        self.cls[h][co] -= 1
        self.cls[a][co] -= 1
        self.cls[h][cn] += 1
        self.cls[a][cn] += 1
        self.slot[r][m] = s
        t = self.st[r][s]
        self.T[h][r] = self.T[a][r] = t

    # ---------------- moves ----------------
    def delta(self, r, changes):
        """changes: list of (m, new_slot). Returns penalty delta without applying."""
        teams = set()
        for m, _ in changes:
            teams.add(self.home[r][m])
            teams.add(self.away[r][m])
        before = self._local(r, teams) + self.ws * self._spread()
        old = [(m, self.slot[r][m]) for m, _ in changes]
        for m, s in changes:
            self._set(r, m, s)
        after = self._local(r, teams) + self.ws * self._spread()
        for m, s in old:
            self._set(r, m, s)
        return after - before

    def apply(self, r, changes, d):
        for m, s in changes:
            self._set(r, m, s)
        self.penalty += d

    def problem_matches(self):
        """Matches whose teams have short rest or unequal rest around them."""
        T, R = self.T, self.R
        out = []
        for r in range(R):
            for m in range(self.M):
                h, a = self.home[r][m], self.away[r][m]
                bad = False
                for t in (h, a):
                    if r >= 1 and T[t][r] - T[t][r - 1] < self.comf:
                        bad = True
                    if r + 1 < R and T[t][r + 1] - T[t][r] < self.comf:
                        bad = True
                if not bad and r >= 1:
                    d = abs((T[h][r] - T[h][r - 1]) - (T[a][r] - T[a][r - 1]))
                    bad = d > self.tol
                if bad:
                    out.append((r, m))
        return out

    def slots_array(self):
        return np.array(self.slot, dtype=np.int64)


def slot_local_search(inst: Instance, sch: Schedule, penalty: float,
                      rng: np.random.Generator, max_steps: int = 60,
                      max_fail: int = 15):
    """Best-improvement descent: each step takes one problem match (or a random match
    when none is left), tries every other slot and every swap inside its round, and
    applies the best strictly improving change. Returns (slots, penalty, deltas_done,
    improvements)."""
    st = SlotState(inst, sch, penalty)
    probs = st.problem_matches()
    deltas = improvements = fails = 0
    for _ in range(max_steps):
        if probs and rng.random() < 0.8:
            r, m = probs[rng.integers(len(probs))]
        else:
            r, m = int(rng.integers(st.R)), int(rng.integers(st.M))
        best_d, best_ch = 0.0, None
        cur = st.slot[r][m]
        for s in range(st.nsl[r]):
            if s != cur:
                ch = [(m, s)]
                d = st.delta(r, ch)
                deltas += 1
                if d < best_d - 1e-9:
                    best_d, best_ch = d, ch
        for m2 in range(st.M):
            if m2 != m and st.slot[r][m2] != cur:
                ch = [(m, st.slot[r][m2]), (m2, cur)]
                d = st.delta(r, ch)
                deltas += 1
                if d < best_d - 1e-9:
                    best_d, best_ch = d, ch
        if best_ch is None:
            fails += 1
            if fails >= max_fail:
                break
            continue
        st.apply(r, best_ch, best_d)
        improvements += 1
        fails = 0
        probs = st.problem_matches() if improvements % 5 == 0 else probs
    return st.slots_array(), st.penalty, deltas, improvements
