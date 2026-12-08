"""Tkinter graphical user interface for the sports tournament scheduler.

Tabs:
  1 Problem   enter the league parameters or load an instance file
  2 Run       choose one algorithm, set its parameters, watch it solve, see the metrics
  3 Schedule  browse the season calendar and the home/away pattern of the last run
  4 Compare   run several algorithms on the same instance and compare them side by side

Solving runs in a worker thread and reports progress through a queue, so the window
stays responsive and a run can be stopped at any time.
"""
from __future__ import annotations

import csv
import json
import queue
import threading
import time
import tkinter as tk
import tracemalloc
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .constraints import HARD_KEYS, SOFT_KEYS, evaluate
from .constructive import backtracking_search, berger_baseline, greedy_baseline
from .evolution import EAConfig, random_search, run_ea
from .instance import Instance, make_instance
from .selection import METHODS as SELECTION_METHODS
from .report_io import (_violation_cells, calendar_html, schedule_rows,
                        write_schedule_csv)

ALGORITHMS = ["Memetic algorithm (MA)", "Genetic algorithm (GA)", "Backtracking search",
              "Random search", "Greedy constructor", "Baseline schedule (Berger table)"]
SHORT = {"Memetic algorithm (MA)": "MA", "Genetic algorithm (GA)": "GA",
         "Backtracking search": "Backtracking", "Random search": "Random search",
         "Greedy constructor": "Greedy", "Baseline schedule (Berger table)": "Baseline"}
COLOURS = {"MA": "#d0571b", "GA": "#1f5fbf", "Backtracking": "#2e8b57",
           "Random search": "#7f7f7f", "Greedy": "#8e44ad", "Baseline": "#000000"}


class InputError(ValueError):
    """Raised when a value typed by the user is missing or out of range."""


def solve(inst: Instance, algo: str, p: dict, on_progress=None, should_stop=None,
          measure_memory: bool = False) -> dict:
    """Run one algorithm on one instance and return a uniform result dictionary.

    The dictionary holds the schedule, its evaluation, the run time in seconds, the
    number of iterations (generations, samples or nodes), a convergence curve as
    (seconds, best penalty) points and, when requested, the peak memory in MB.
    """
    short = SHORT[algo]
    curve, extra = [], {}
    if measure_memory:
        tracemalloc.start()
    t0 = time.perf_counter()
    if short in ("GA", "MA"):
        cfg = EAConfig(population_size=p["population"], max_evaluations=p["budget"],
                       crossover_rate=p["crossover_rate"], mutation_rate=p["mutation_rate"],
                       perm_crossover=p["perm_crossover"], ls_prob=p["ls_prob"],
                       selection=p["selection"],
                       local_search=(short == "MA"), seed=p["seed"])

        def prog(h):
            curve.append((h["seconds"], h["best_penalty"]))
            if on_progress:
                on_progress(short, h["units"] / cfg.max_evaluations, h["seconds"],
                            h["best_penalty"], h["mean_penalty"], h["generation"])
        res = run_ea(inst, cfg, on_progress=prog, should_stop=should_stop)
        sch = res.schedule
        extra = {"iterations": res.generations, "iteration_name": "generations",
                 "full evaluations": res.evaluations,
                 "delta evaluations": res.delta_evaluations,
                 "local-search calls": res.ls_calls}
    elif short == "Random search":
        def prog(h):
            curve.append((h["seconds"], h["best_penalty"]))
            if on_progress:
                on_progress(short, h["evaluations"] / p["budget"], h["seconds"],
                            h["best_penalty"], None, h["evaluations"])
        res = random_search(inst, max_evaluations=int(p["budget"]), seed=p["seed"],
                            on_progress=prog, should_stop=should_stop)
        sch = res.schedule
        extra = {"iterations": res.evaluations, "iteration_name": "samples",
                 "full evaluations": res.evaluations}
    elif short == "Backtracking":
        def imp(sec, nodes, pen):
            curve.append((sec, pen))
            if on_progress:
                on_progress(short, min(1.0, sec / p["time_limit"]), sec, pen, None, nodes)
        res = backtracking_search(inst, time_limit=p["time_limit"], on_improve=imp,
                                  should_stop=should_stop)
        if res.schedule is None:
            raise RuntimeError("Backtracking found no feasible schedule within the "
                               "time limit. Increase the time limit and try again.")
        sch = res.schedule
        extra = {"iterations": res.nodes, "iteration_name": "nodes",
                 "backtracks": res.backtracks, "complete schedules found": res.solutions,
                 "first schedule after (s)": round(res.first_solution_seconds, 4)}
    else:
        sch = greedy_baseline(inst) if short == "Greedy" else berger_baseline(inst)
        extra = {"iterations": 1, "iteration_name": "construction pass"}
    seconds = time.perf_counter() - t0
    memory = None
    if measure_memory:
        memory = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()
    ev = evaluate(inst, sch, check_structure=True)
    if not curve or curve[-1][1] != ev.penalty:
        curve.append((seconds, ev.penalty))
    return {"algorithm": short, "schedule": sch, "evaluation": ev, "seconds": seconds,
            "memory_mb": memory, "curve": curve, "extra": extra, "params": dict(p)}


class App(tk.Tk):
    """Main window."""

    def __init__(self):
        super().__init__()
        self.title("Sports Tournament Scheduler - GA, MA and baselines (Group 34, Project 11)")
        self.geometry("1280x820")
        self.minsize(1100, 700)
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TLabel", font=("DejaVu Sans", 10))
        style.configure("TButton", font=("DejaVu Sans", 10), padding=4)
        style.configure("Head.TLabel", font=("DejaVu Sans", 11, "bold"))
        style.configure("Big.TLabel", font=("DejaVu Sans", 14, "bold"))
        style.configure("Treeview", font=("DejaVu Sans", 9), rowheight=20)
        style.configure("Treeview.Heading", font=("DejaVu Sans", 9, "bold"))

        self.inst: Instance | None = None
        self.last: dict | None = None          # result of the last single run
        self.compare_rows: list[dict] = []     # one row per algorithm in the comparison
        self.compare_curves: dict = {}
        self.q: queue.Queue = queue.Queue()
        self.stop_flag = threading.Event()
        self.worker: threading.Thread | None = None

        self.status = tk.StringVar(value="Step 1: generate or load a league on the Problem tab.")
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=6, pady=(6, 0))
        self._build_problem_tab()
        self._build_run_tab()
        self._build_schedule_tab()
        self._build_compare_tab()
        ttk.Label(self, textvariable=self.status, relief="sunken", anchor="w").pack(
            fill="x", padx=6, pady=4)
        self.after(100, self._poll)

    # ------------------------------------------------------------------ helpers
    def _num(self, var: tk.Variable, name: str, kind=float, lo=None, hi=None):
        """Read and validate one numeric input field."""
        try:
            v = kind(str(var.get()).strip())
        except ValueError:
            raise InputError(f"'{name}' must be a number, not '{var.get()}'.")
        if lo is not None and v < lo or hi is not None and v > hi:
            raise InputError(f"'{name}' must be between {lo} and {hi} (got {v}).")
        return v

    def _need_instance(self) -> bool:
        if self.inst is None:
            messagebox.showerror("No league yet", "Generate or load a league on the "
                                 "Problem tab before running an algorithm.")
            self.nb.select(0)
            return False
        return True

    def _busy(self) -> bool:
        if self.worker is not None and self.worker.is_alive():
            messagebox.showwarning("Still running", "An algorithm is still running. "
                                   "Wait for it to finish or press Stop.")
            return True
        return False

    # ------------------------------------------------------------------ tab 1
    def _build_problem_tab(self):
        tab = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab, text=" 1  Problem ")
        left = ttk.LabelFrame(tab, text="League parameters", padding=10)
        left.pack(side="left", fill="y")
        self.v_n = tk.StringVar(value="12")
        self.v_iseed = tk.StringVar(value="1")
        self.v_blackout = tk.StringVar(value="0.04")
        rows = [("Number of teams (even, 4 to 24)", self.v_n),
                ("Instance seed (same seed = same league)", self.v_iseed),
                ("Ground closure rate per round (0 to 0.2)", self.v_blackout)]
        for i, (lab, var) in enumerate(rows):
            ttk.Label(left, text=lab).grid(row=i, column=0, sticky="w", pady=4)
            ttk.Entry(left, textvariable=var, width=8).grid(row=i, column=1, padx=8)
        ttk.Button(left, text="Generate league", command=self.generate).grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=(12, 4))
        ttk.Button(left, text="Load instance file (.json)...", command=self.load).grid(
            row=4, column=0, columnspan=2, sticky="ew", pady=4)
        ttk.Button(left, text="Save this league (.json)...", command=self.save_instance).grid(
            row=5, column=0, columnspan=2, sticky="ew", pady=4)
        ttk.Label(left, wraplength=330, justify="left", text=(
            "Model: mirrored double round robin on a dated calendar.\n\n"
            "Hard rules: H1 every pair meets home and away, H2 one match per team "
            "per round, H3 one match per ground per day, H4 no home match at a closed "
            "ground, H5 at least 48 h rest, H6 slot capacity.\n\n"
            "Soft terms: S1 rest below 72 h, S2 rest mismatch between opponents, "
            "S3 kick-off class balance, S4 home/away breaks.\n\n"
            "Penalty = 1000 x hard violations + S1 + S2 + 2 x S3 + S4.")).grid(
            row=6, column=0, columnspan=2, sticky="w", pady=(16, 0))
        right = ttk.Frame(tab)
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))
        self.inst_title = ttk.Label(right, text="No league loaded", style="Big.TLabel")
        self.inst_title.pack(anchor="w")
        self.inst_info = ttk.Label(right, text="", justify="left")
        self.inst_info.pack(anchor="w", pady=(2, 8))
        pan = ttk.Frame(right)
        pan.pack(fill="both", expand=True)
        self.team_tree = self._tree(pan, [("team", "Team", 90), ("ground", "Home ground", 100),
                                          ("shared", "Shared with", 100),
                                          ("closed", "Ground closed in rounds", 180)])
        self.round_tree = self._tree(pan, [("round", "Round", 50), ("type", "Type", 70),
                                           ("date", "First day", 85),
                                           ("slots", "Slots", 55),
                                           ("cap", "Capacity", 70)], expand=False)

    def _tree(self, parent, cols, height=18, expand=True):
        """Create a table (Treeview) with a vertical scrollbar."""
        frame = ttk.Frame(parent)
        frame.pack(side="left", fill="both", expand=expand, padx=(0, 6))
        tree = ttk.Treeview(frame, columns=[c[0] for c in cols], show="headings", height=height)
        for key, text, width in cols:
            tree.heading(key, text=text)
            tree.column(key, width=width, minwidth=width, anchor="center")
        sb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        return tree

    def generate(self):
        """Generate a league from the three input fields."""
        try:
            n = self._num(self.v_n, "Number of teams", int, 4, 24)
            if n % 2:
                raise InputError("The number of teams must be even. For an odd league, "
                                 "add a bye team.")
            seed = self._num(self.v_iseed, "Instance seed", int, 0, 10**6)
            rate = self._num(self.v_blackout, "Ground closure rate", float, 0, 0.2)
        except InputError as e:
            messagebox.showerror("Invalid league parameters", str(e))
            return
        self._set_instance(make_instance(n, seed=seed, blackout_rate=rate))

    def load(self):
        path = filedialog.askopenfilename(filetypes=[("Instance JSON", "*.json")])
        if not path:
            return
        try:
            self._set_instance(Instance.from_json(path))
        except Exception as e:                      # malformed or wrong file
            messagebox.showerror("Cannot load instance", f"{Path(path).name} is not a valid "
                                 f"instance file.\n\nDetails: {e}")

    def save_instance(self):
        if not self._need_instance():
            return
        path = filedialog.asksaveasfilename(defaultextension=".json",
                                            initialfile=f"{self.inst.name}.json")
        if path:
            self.inst.to_json(path)
            self.status.set(f"League saved to {path}")

    def _set_instance(self, inst: Instance):
        """Store the league and refresh the Problem tab tables."""
        self.inst = inst
        self.last = None
        self.inst_title.config(text=f"League {inst.name}")
        mid = sum(t == "midweek" for t in inst.round_template)
        self.inst_info.config(text=(
            f"{inst.n} teams, {len(inst.venues)} grounds, {inst.R} rounds "
            f"({inst.R - mid} weekend, {mid} midweek), {inst.R * inst.M} matches, "
            f"{len(inst.blackouts)} ground closures"))
        for tree in (self.team_tree, self.round_tree):
            tree.delete(*tree.get_children())
        for t, name in enumerate(inst.teams):
            v = inst.home_venue[t]
            mates = [inst.teams[u] for u in range(inst.n) if u != t and inst.home_venue[u] == v]
            closed = [str(r + 1) for vv, r in inst.blackouts if vv == v]
            self.team_tree.insert("", "end", values=(name, inst.venues[v],
                                                     ", ".join(mates) or "-",
                                                     ", ".join(closed) or "-"))
        for r in range(inst.R):
            self.round_tree.insert("", "end", values=(r + 1, inst.round_template[r],
                                                      inst.round_dates[r], int(inst.n_slots[r]),
                                                      int(inst.slot_cap[r])))
        self.v_budget.set(str(max(5000, (inst.n - 4) * 2500)))
        self.v_time.set(str(max(2, inst.n // 2 - 2)))
        self.status.set(f"League {inst.name} ready. Step 2: choose an algorithm on the Run tab.")

    # ------------------------------------------------------------------ tab 2
    def _build_run_tab(self):
        tab = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab, text=" 2  Run ")
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y")
        box = ttk.LabelFrame(left, text="Algorithm", padding=8)
        box.pack(fill="x")
        self.v_algo = tk.StringVar(value=ALGORITHMS[0])
        ttk.Combobox(box, textvariable=self.v_algo, values=ALGORITHMS, state="readonly",
                     width=34).pack()
        par = ttk.LabelFrame(left, text="Parameters", padding=8)
        par.pack(fill="x", pady=8)
        self.v_budget = tk.StringVar(value="20000")
        self.v_pop = tk.StringVar(value="60")
        self.v_mut = tk.StringVar(value="0.02")
        self.v_cx = tk.StringVar(value="0.9")
        self.v_perm = tk.StringVar(value="ox")
        self.v_sel = tk.StringVar(value="tournament")
        self.v_ls = tk.StringVar(value="0.5")
        self.v_seed = tk.StringVar(value="1")
        self.v_time = tk.StringVar(value="4")
        self.v_mem = tk.BooleanVar(value=False)
        fields = [("Budget in evaluation units (GA, MA, random)", self.v_budget),
                  ("Population size (GA, MA)", self.v_pop),
                  ("Mutation rate per gene (GA, MA)", self.v_mut),
                  ("Crossover rate (GA, MA)", self.v_cx),
                  ("Local-search probability (MA)", self.v_ls),
                  ("Random seed", self.v_seed),
                  ("Time limit in seconds (backtracking)", self.v_time)]
        for i, (lab, var) in enumerate(fields):
            ttk.Label(par, text=lab).grid(row=i, column=0, sticky="w", pady=2)
            ttk.Entry(par, textvariable=var, width=9).grid(row=i, column=1, padx=6)
        ttk.Label(par, text="Permutation crossover (GA, MA)").grid(row=7, column=0, sticky="w")
        ttk.Combobox(par, textvariable=self.v_perm, values=["ox", "pmx"], state="readonly",
                     width=7).grid(row=7, column=1, padx=6, pady=2)
        ttk.Label(par, text="Parent selection (GA, MA)").grid(row=8, column=0, sticky="w")
        ttk.Combobox(par, textvariable=self.v_sel, values=SELECTION_METHODS, state="readonly",
                     width=14).grid(row=9, column=0, columnspan=2, sticky="e", padx=6, pady=2)
        ttk.Checkbutton(par, text="Measure peak memory (run is slower)",
                        variable=self.v_mem).grid(row=10, column=0, columnspan=2, sticky="w")
        btn = ttk.Frame(left)
        btn.pack(fill="x")
        self.b_run = ttk.Button(btn, text="Run", command=self.run_one)
        self.b_run.pack(side="left", expand=True, fill="x")
        self.b_stop = ttk.Button(btn, text="Stop", command=self.stop_flag.set, state="disabled")
        self.b_stop.pack(side="left", expand=True, fill="x", padx=(6, 0))
        self.progress = ttk.Progressbar(left, maximum=1.0)
        self.progress.pack(fill="x", pady=8)
        res = ttk.LabelFrame(left, text="Solution and metrics", padding=8)
        res.pack(fill="both", expand=True)
        self.metrics = tk.Text(res, width=44, height=12, font=("DejaVu Sans Mono", 9),
                               relief="flat", background="#f7f7f7")
        self.metrics.pack(fill="both", expand=True)
        self.metrics.insert("end", "Run an algorithm to see its result here.")
        self.metrics.config(state="disabled")
        exp = ttk.Frame(left)
        exp.pack(fill="x", pady=(8, 0))
        ttk.Button(exp, text="Export schedule (.csv)", command=self.export_schedule).pack(
            side="left", expand=True, fill="x")
        ttk.Button(exp, text="Export summary (.json)", command=self.export_summary).pack(
            side="left", expand=True, fill="x", padx=(6, 0))
        right = ttk.Frame(tab)
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))
        ttk.Label(right, text="Solving process", style="Head.TLabel").pack(anchor="w")
        self.fig_run = Figure(figsize=(6, 3.6), dpi=100)
        self.ax_run = self.fig_run.add_subplot(111)
        self.cv_run = FigureCanvasTkAgg(self.fig_run, master=right)
        self.cv_run.get_tk_widget().pack(fill="both", expand=True)
        self.log = tk.Text(right, height=7, font=("DejaVu Sans Mono", 9))
        self.log.pack(fill="x", pady=(6, 0))
        self._reset_run_plot("Best penalty during the run")

    def _params(self) -> dict:
        """Read and validate every parameter field of the Run tab."""
        return {"budget": self._num(self.v_budget, "Budget", float, 100, 500_000),
                "population": self._num(self.v_pop, "Population size", int, 4, 500),
                "mutation_rate": self._num(self.v_mut, "Mutation rate", float, 0, 1),
                "crossover_rate": self._num(self.v_cx, "Crossover rate", float, 0, 1),
                "ls_prob": self._num(self.v_ls, "Local-search probability", float, 0, 1),
                "seed": self._num(self.v_seed, "Random seed", int, 0, 10**9),
                "time_limit": self._num(self.v_time, "Time limit", float, 0.1, 300),
                "perm_crossover": self.v_perm.get(), "selection": self.v_sel.get()}

    def _reset_run_plot(self, title):
        self.ax_run.clear()
        self.ax_run.set_title(title, fontsize=10)
        self.ax_run.set_xlabel("Elapsed time (s)")
        self.ax_run.set_ylabel("Penalty (log scale)")
        self.ax_run.set_yscale("log")
        self.ax_run.grid(alpha=0.3)
        self.run_x, self.run_best, self.run_mean = [], [], []
        (self.ln_best,) = self.ax_run.plot([], [], color="#d0571b", lw=2, label="best in population")
        (self.ln_mean,) = self.ax_run.plot([], [], color="#1f5fbf", lw=1, ls="--",
                                           label="population mean")
        self.ax_run.legend(fontsize=8, frameon=False)
        self.fig_run.tight_layout()
        self.cv_run.draw_idle()

    def run_one(self):
        """Start one algorithm in a worker thread."""
        if not self._need_instance() or self._busy():
            return
        try:
            p = self._params()
        except InputError as e:
            messagebox.showerror("Invalid parameter", str(e))
            return
        algo = self.v_algo.get()
        self._reset_run_plot(f"{SHORT[algo]} on {self.inst.name}: penalty during the run")
        self.log.delete("1.0", "end")
        self._log(f"Started {algo} on {self.inst.name} (seed {p['seed']})")
        inst, mem = self.inst, self.v_mem.get()     # Tk variables are read in the GUI thread
        self._start(lambda: self.q.put(("done", solve(
            inst, algo, p, self._progress_cb, self.stop_flag.is_set, mem))))

    def _start(self, job):
        """Run job() in a background thread and forward any error to the window."""
        self.stop_flag.clear()
        self.b_run.config(state="disabled")
        self.b_cmp.config(state="disabled")
        self.b_stop.config(state="normal")
        self.progress["value"] = 0

        def wrapped():
            try:
                job()
            except Exception as e:                   # shown to the user by _poll
                import traceback
                traceback.print_exc()
                self.q.put(("error", f"{type(e).__name__}: {e}"))
        self.worker = threading.Thread(target=wrapped, daemon=True)
        self.worker.start()

    def _progress_cb(self, name, frac, sec, best, mean, it):
        self.q.put(("progress", name, frac, sec, best, mean, it))

    def _log(self, text):
        self.log.insert("end", text + "\n")
        self.log.see("end")

    def _poll(self):
        """Handle messages from the worker thread (runs in the GUI thread)."""
        redraw = False
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "progress":
                    _, name, frac, sec, best, mean, it = msg
                    self.progress["value"] = frac
                    self.status.set(f"{name}: iteration {it}, best penalty {best:.2f}, "
                                    f"{sec:.1f} s")
                    if self.mode == "single":
                        self.run_x.append(sec)
                        self.run_best.append(best)
                        self.run_mean.append(mean if mean is not None else np.nan)
                        if len(self.run_x) % 10 == 1:
                            self._log(f"  t={sec:7.2f}s  iteration {it:>7}  best {best:10.2f}")
                        redraw = True
                elif kind == "done":
                    self._finish_single(msg[1])
                elif kind == "cmp_step":
                    self.cmp_status.config(text=msg[1])
                elif kind == "cmp_done":
                    self._finish_compare(msg[1], msg[2])
                elif kind == "error":
                    self._idle()
                    messagebox.showerror("Run failed", msg[1])
        except queue.Empty:
            pass
        if redraw:
            self.ln_best.set_data(self.run_x, self.run_best)
            self.ln_mean.set_data(self.run_x, self.run_mean)
            self.ax_run.relim()
            self.ax_run.autoscale_view()
            self.cv_run.draw_idle()
        self.after(100, self._poll)

    mode = "single"

    def _idle(self):
        self.b_run.config(state="normal")
        self.b_cmp.config(state="normal")
        self.b_stop.config(state="disabled")
        self.progress["value"] = 0.999

    def _finish_single(self, res: dict):
        """Show the result of a single run."""
        self._idle()
        self.last = res
        ev, ex = res["evaluation"], res["extra"]
        if len(self.run_x) < 2:                    # constructive methods: draw one point
            self.ax_run.plot([c[0] for c in res["curve"]], [c[1] for c in res["curve"]],
                             "o-", color="#d0571b")
            self.cv_run.draw_idle()
        lines = [f"Algorithm      {res['algorithm']}",
                 f"Feasible       {'YES' if ev.feasible else 'NO'} "
                 f"({ev.hard_total} hard violations)",
                 f"Penalty        {ev.penalty:.2f}",
                 f"Run time       {res['seconds']:.3f} s",
                 f"Iterations     {ex['iterations']} {ex['iteration_name']}"]
        if res["memory_mb"] is not None:
            lines.append(f"Peak memory    {res['memory_mb']:.2f} MB")
        for k, v in ex.items():
            if k not in ("iterations", "iteration_name"):
                lines.append(f"{k[:1].upper() + k[1:]:<26}{v}")
        lines.append("")
        lines.append("Hard rules  " + "  ".join(f"{k[:2]}={getattr(ev, k)}" for k in HARD_KEYS))
        lines.append("Soft terms  " + "  ".join(f"{k[:2]}={getattr(ev, k):.1f}" for k in SOFT_KEYS))
        lines.append(f"Rest        mean {ev.mean_rest_hours:.0f} h, min {ev.min_rest_hours:.0f} h")
        if self.stop_flag.is_set():
            lines.append("\nStopped by the user: best schedule so far.")
        self.metrics.config(state="normal")
        self.metrics.delete("1.0", "end")
        self.metrics.insert("end", "\n".join(lines))
        self.metrics.config(state="disabled")
        self._log(f"Finished: penalty {ev.penalty:.2f}, feasible {ev.feasible}, "
                  f"{res['seconds']:.2f} s")
        self.status.set(f"{res['algorithm']} finished. Open the Schedule tab to see the season.")
        self._show_schedule(res)

    def export_schedule(self):
        if self.last is None:
            messagebox.showinfo("Nothing to export", "Run an algorithm first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv", initialfile=f"schedule_{self.last['algorithm']}.csv")
        if path:
            write_schedule_csv(self.inst, self.last["schedule"], path)
            self.status.set(f"Schedule exported to {path}")

    def summary_dict(self) -> dict:
        res = self.last
        return {"instance": self.inst.name, "algorithm": res["algorithm"],
                "seconds": round(res["seconds"], 4), "memory_mb": res["memory_mb"],
                "parameters": res["params"], "evaluation": res["evaluation"].as_dict(),
                **{k: v for k, v in res["extra"].items()}}

    def export_summary(self):
        if self.last is None:
            messagebox.showinfo("Nothing to export", "Run an algorithm first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".json", initialfile=f"summary_{self.last['algorithm']}.json")
        if path:
            Path(path).write_text(json.dumps(self.summary_dict(), indent=2, default=str))
            self.status.set(f"Summary exported to {path}")

    # ------------------------------------------------------------------ tab 3
    def _build_schedule_tab(self):
        tab = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab, text=" 3  Schedule ")
        top = ttk.Frame(tab)
        top.pack(fill="x")
        self.sched_title = ttk.Label(top, text="No schedule yet", style="Head.TLabel")
        self.sched_title.pack(side="left")
        ttk.Button(top, text="Open calendar in browser (.html)",
                   command=self.export_html).pack(side="right")
        self.v_team = tk.StringVar(value="All teams")
        self.team_box = ttk.Combobox(top, textvariable=self.v_team, state="readonly", width=14,
                                     values=["All teams"])
        self.team_box.pack(side="right", padx=8)
        self.team_box.bind("<<ComboboxSelected>>", lambda e: self._fill_schedule())
        ttk.Label(top, text="Show:").pack(side="right")
        body = ttk.Frame(tab)
        body.pack(fill="both", expand=True, pady=(8, 0))
        self.sched_tree = self._tree(body, [("round", "Round", 50), ("date", "Date", 85),
                                            ("kick", "Kick-off", 80), ("home", "Home", 80),
                                            ("away", "Away", 80), ("venue", "Ground", 80),
                                            ("note", "Rule broken", 100)], height=28)
        self.sched_tree.tag_configure("bad", background="#ffd6d6")
        self.sched_tree.tag_configure("mid", background="#eef3fb")
        self.fig_sch = Figure(figsize=(5.4, 5), dpi=100)
        self.ax_sch = self.fig_sch.add_subplot(111)
        self.cv_sch = FigureCanvasTkAgg(self.fig_sch, master=body)
        self.cv_sch.get_tk_widget().pack(side="left", fill="both", expand=True)

    def _show_schedule(self, res: dict):
        """Fill the Schedule tab from a result."""
        inst, sch, ev = self.inst, res["schedule"], res["evaluation"]
        self.sched_title.config(text=(
            f"{res['algorithm']} schedule for {inst.name}: penalty {ev.penalty:.2f}, "
            f"{'feasible' if ev.feasible else str(ev.hard_total) + ' hard violations'}"))
        self.team_box.config(values=["All teams"] + inst.teams)
        self.v_team.set("All teams")
        self._fill_schedule()
        rr = np.arange(inst.R)[:, None]
        home = np.zeros((inst.n, inst.R))
        home[sch.home, rr] = 1
        self.ax_sch.clear()
        self.ax_sch.imshow(home, cmap="Blues", aspect="auto", vmin=-0.3, vmax=1.6)
        for t, r in zip(*np.nonzero(home[:, 1:] == home[:, :-1])):
            self.ax_sch.plot([r + 0.5], [t], marker="|", color="#c0392b", ms=9, mew=2)
        self.ax_sch.set_yticks(range(inst.n))
        self.ax_sch.set_yticklabels([t.replace("Team ", "") for t in inst.teams], fontsize=8)
        self.ax_sch.set_xticks(range(0, inst.R, 2))
        self.ax_sch.set_xticklabels(range(1, inst.R + 1, 2), fontsize=7)
        self.ax_sch.set_xlabel("Round")
        self.ax_sch.set_title(f"Home (dark) / away (light) pattern; red bar = break "
                              f"({int(ev.S4_breaks)} breaks)", fontsize=9)
        self.fig_sch.tight_layout()
        self.cv_sch.draw_idle()

    def _fill_schedule(self):
        if self.last is None:
            return
        inst, sch = self.inst, self.last["schedule"]
        bad = _violation_cells(inst, sch)
        notes = {}
        for (r, m), why in bad.items():
            notes[(r + 1, inst.teams[int(sch.home[r, m])])] = why
        team = self.v_team.get()
        self.sched_tree.delete(*self.sched_tree.get_children())
        for row in schedule_rows(inst, sch):
            if team != "All teams" and team not in (row["home"], row["away"]):
                continue
            why = notes.get((row["round"], row["home"]), "")
            tag = "bad" if why else ("mid" if row["round_type"] == "midweek" else "")
            self.sched_tree.insert("", "end", tags=(tag,), values=(
                row["round"], row["date"], row["kick_off"], row["home"].replace("Team ", ""),
                row["away"].replace("Team ", ""), row["venue"], why))

    def export_html(self):
        if self.last is None:
            messagebox.showinfo("Nothing to show", "Run an algorithm first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".html", initialfile=f"calendar_{self.last['algorithm']}.html")
        if path:
            Path(path).write_text(calendar_html(self.inst, self.last["schedule"],
                                                f"{self.last['algorithm']} schedule",
                                                self.last["evaluation"]))
            webbrowser.open(Path(path).resolve().as_uri())

    # ------------------------------------------------------------------ tab 4
    def _build_compare_tab(self):
        tab = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab, text=" 4  Compare ")
        top = ttk.Frame(tab)
        top.pack(fill="x")
        ttk.Label(top, text="Algorithms:").pack(side="left")
        self.cmp_vars = {}
        for a in ALGORITHMS:
            var = tk.BooleanVar(value=True)
            self.cmp_vars[a] = var
            ttk.Checkbutton(top, text=SHORT[a], variable=var).pack(side="left", padx=3)
        ttk.Label(top, text="   Runs per algorithm:").pack(side="left")
        self.v_runs = tk.StringVar(value="5")
        ttk.Entry(top, textvariable=self.v_runs, width=4).pack(side="left", padx=4)
        self.b_cmp = ttk.Button(top, text="Run comparison", command=self.run_compare)
        self.b_cmp.pack(side="left", padx=8)
        ttk.Button(top, text="Export table (.csv)", command=self.export_compare).pack(side="right")
        ttk.Button(top, text="Export chart (.png)", command=self.export_chart).pack(
            side="right", padx=6)
        self.cmp_status = ttk.Label(tab, text="All algorithms use the same league, the same "
                                    "budget and the parameters of the Run tab. Seeds are "
                                    "seed, seed+1, ...")
        self.cmp_status.pack(anchor="w", pady=6)
        frame = ttk.Frame(tab)
        frame.pack(fill="x")
        self.cmp_tree = self._tree(frame, [
            ("algo", "Algorithm", 110), ("runs", "Runs", 45), ("ok", "Feasible (%)", 80),
            ("mean", "Mean penalty", 95), ("sd", "Std. dev.", 80), ("best", "Best", 80),
            ("worst", "Worst", 80), ("time", "Mean time (s)", 95), ("mem", "Peak memory (MB)", 110),
            ("s1", "S1 rest", 65), ("s2", "S2 mismatch", 80), ("s3", "S3 slots", 65),
            ("s4", "S4 breaks", 70)], height=7)
        self.fig_cmp = Figure(figsize=(11, 3.8), dpi=100)
        self.ax_c1, self.ax_c2, self.ax_c3 = self.fig_cmp.subplots(1, 3)
        self.cv_cmp = FigureCanvasTkAgg(self.fig_cmp, master=tab)
        self.cv_cmp.get_tk_widget().pack(fill="both", expand=True, pady=(8, 0))

    def run_compare(self):
        """Run every ticked algorithm several times on the current league."""
        if not self._need_instance() or self._busy():
            return
        try:
            p = self._params()
            runs = self._num(self.v_runs, "Runs per algorithm", int, 1, 30)
        except InputError as e:
            messagebox.showerror("Invalid parameter", str(e))
            return
        chosen = [a for a in ALGORITHMS if self.cmp_vars[a].get()]
        if len(chosen) < 2:
            messagebox.showerror("Nothing to compare", "Tick at least two algorithms.")
            return
        inst, mem = self.inst, self.v_mem.get()
        self.mode = "compare"

        def job():
            rows, curves = [], {}
            for a in chosen:
                short = SHORT[a]
                n_runs = runs if short in ("GA", "MA", "Random search") else 1
                results = []
                for k in range(n_runs):
                    if self.stop_flag.is_set():
                        break
                    self.q.put(("cmp_step", f"Running {short}: run {k + 1} of {n_runs} ..."))
                    q = dict(p, seed=p["seed"] + k)
                    results.append(solve(inst, a, q, self._progress_cb,
                                         self.stop_flag.is_set, mem))
                if not results:
                    continue
                pen = np.array([r["evaluation"].penalty for r in results])
                evs = [r["evaluation"] for r in results]
                rows.append({
                    "algorithm": short, "runs": len(results),
                    "feasible_pct": 100 * np.mean([e.feasible for e in evs]),
                    "mean_penalty": pen.mean(), "sd_penalty": pen.std(ddof=1) if len(pen) > 1 else 0.0,
                    "best_penalty": pen.min(), "worst_penalty": pen.max(),
                    "mean_seconds": np.mean([r["seconds"] for r in results]),
                    "peak_memory_mb": (max(r["memory_mb"] for r in results) if mem else None),
                    "S1": np.mean([e.S1_rest_deficit_days for e in evs]),
                    "S2": np.mean([e.S2_rest_mismatch_days for e in evs]),
                    "S3": np.mean([e.S3_slot_spread for e in evs]),
                    "S4": np.mean([e.S4_breaks for e in evs])})
                curves[short] = results[int(np.argsort(pen)[len(pen) // 2])]["curve"]
            self.q.put(("cmp_done", rows, curves))
        self._start(job)

    def _finish_compare(self, rows, curves):
        """Fill the comparison table and draw the three comparison charts."""
        self._idle()
        self.mode = "single"
        self.compare_rows, self.compare_curves = rows, curves
        self.cmp_tree.delete(*self.cmp_tree.get_children())
        for r in rows:
            mem = "-" if r["peak_memory_mb"] is None else f"{r['peak_memory_mb']:.2f}"
            self.cmp_tree.insert("", "end", values=(
                r["algorithm"], r["runs"], f"{r['feasible_pct']:.0f}", f"{r['mean_penalty']:.2f}",
                f"{r['sd_penalty']:.2f}", f"{r['best_penalty']:.2f}", f"{r['worst_penalty']:.2f}",
                f"{r['mean_seconds']:.3f}", mem, f"{r['S1']:.1f}", f"{r['S2']:.1f}",
                f"{r['S3']:.1f}", f"{r['S4']:.1f}"))
        names = [r["algorithm"] for r in rows]
        cols = [COLOURS[n] for n in names]
        for ax in (self.ax_c1, self.ax_c2, self.ax_c3):
            ax.clear()
        for n in names:
            c = curves[n]
            self.ax_c1.step([x for x, _ in c], [y for _, y in c], where="post",
                            color=COLOURS[n], lw=2, label=n, marker="o" if len(c) < 3 else None)
        self.ax_c1.set_xscale("symlog", linthresh=0.01)
        self.ax_c1.set_yscale("log")
        self.ax_c1.set_xlabel("Elapsed time (s)")
        self.ax_c1.set_ylabel("Best penalty (log)")
        self.ax_c1.set_title("Convergence (median run)", fontsize=10)
        self.ax_c1.legend(fontsize=7, frameon=False)
        self.ax_c2.bar(names, [r["mean_penalty"] for r in rows],
                       yerr=[r["sd_penalty"] for r in rows], color=cols, capsize=3)
        self.ax_c2.set_yscale("log")
        self.ax_c2.set_title("Mean final penalty (log), bar = 1 s.d.", fontsize=10)
        self.ax_c3.bar(names, [r["mean_seconds"] for r in rows], color=cols)
        self.ax_c3.set_yscale("log")
        self.ax_c3.set_title("Mean run time in seconds (log)", fontsize=10)
        for ax in (self.ax_c2, self.ax_c3):
            ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        for ax in (self.ax_c1, self.ax_c2, self.ax_c3):
            ax.grid(alpha=0.3)
        self.fig_cmp.tight_layout()
        self.cv_cmp.draw_idle()
        best = min(rows, key=lambda r: r["mean_penalty"])
        self.cmp_status.config(text=f"Done. Lowest mean penalty: {best['algorithm']} "
                               f"({best['mean_penalty']:.2f}) on {self.inst.name}.")
        self.status.set("Comparison finished. Export the table or the chart with the buttons.")

    def export_compare(self):
        if not self.compare_rows:
            messagebox.showinfo("Nothing to export", "Run a comparison first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv",
                                            initialfile=f"comparison_{self.inst.name}.csv")
        if path:
            self.write_compare_csv(path)
            self.status.set(f"Comparison table exported to {path}")

    def write_compare_csv(self, path):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.compare_rows[0].keys()))
            w.writeheader()
            w.writerows(self.compare_rows)

    def export_chart(self):
        if not self.compare_rows:
            messagebox.showinfo("Nothing to export", "Run a comparison first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                            initialfile=f"comparison_{self.inst.name}.png")
        if path:
            self.fig_cmp.savefig(path, dpi=300)
            self.status.set(f"Chart exported to {path}")


def main():
    """Entry point used by src/main.py."""
    App().mainloop()


if __name__ == "__main__":
    main()
