"""Automated GUI test: drives every tab, button and input of the Tkinter application.

Run (needs a display; on a headless Linux machine use xvfb-run):
    python tests/run_gui_checks.py [output_folder]
File dialogs and message boxes are replaced by recorders, so the test runs unattended.
It writes gui_test_log.csv and gui_test_log.md (expected and actual result per step)
and screenshots (if ImageMagick 'import' is available) to the output folder.
"""
import csv
import json
import platform
import subprocess
import sys
import time
import tkinter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib                                   # noqa: E402
import numpy                                        # noqa: E402
from tsched import gui                              # noqa: E402
from tsched.gui import ALGORITHMS, SHORT, App       # noqa: E402
from tsched.selection import METHODS                # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "evidence"
(OUT / "screenshots").mkdir(parents=True, exist_ok=True)
TMP = OUT / "gui_test_outputs"
TMP.mkdir(exist_ok=True)
rows, boxes, next_path = [], [], {"v": ""}


def record(kind):
    def f(title, message="", **kw):
        boxes.append((kind, title, str(message)))
    return f

for kind in ("showerror", "showwarning", "showinfo"):
    setattr(gui.messagebox, kind, record(kind))
gui.filedialog.asksaveasfilename = lambda **kw: next_path["v"]
gui.filedialog.askopenfilename = lambda **kw: next_path["v"]
opened = []
gui.webbrowser.open = lambda url: opened.append(url)

app = App()
app.geometry("1280x820+0+0")


def pump(sec=0.3, until=None, timeout=600):
    t0 = time.time()
    while True:
        app.update()
        time.sleep(0.02)
        if until is None and time.time() - t0 > sec:
            return
        if until is not None and until():
            break
        if time.time() - t0 > timeout:
            raise SystemExit("timeout")
    for _ in range(20):
        app.update()
        time.sleep(0.02)


def idle():
    return not (app.worker and app.worker.is_alive()) and app.q.empty()


def shot(name):
    pump(0.5)
    try:
        subprocess.run(["import", "-window", "root", str(OUT / "screenshots" / f"{name}.png")],
                       check=True, capture_output=True)
    except Exception:
        try:                                    # Windows: use Pillow if it is installed
            from PIL import ImageGrab
            ImageGrab.grab().save(OUT / "screenshots" / f"{name}.png")
        except Exception:
            pass


def check(tab, step, expected, ok, actual):
    rows.append({"id": f"T{len(rows) + 1:02d}", "tab": tab, "step": step, "expected": expected,
                 "actual": str(actual), "result": "PASS" if ok else "FAIL"})
    print(rows[-1]["id"], rows[-1]["result"], step, "->", actual, flush=True)


def last_box():
    return boxes[-1] if boxes else ("", "", "")


# ------------------------------------------------------------------ Problem tab
boxes.clear(); app.run_one()
check("Run", "Press Run before any league exists", "Error 'No league yet'; no run starts",
      last_box()[1] == "No league yet" and app.worker is None, last_box()[1])
for val, field in [("7", "odd number"), ("abc", "not a number"), ("2", "below range"), ("40", "above range")]:
    boxes.clear(); app.v_n.set(val); app.generate()
    check("Problem", f"Generate with number of teams = '{val}' ({field})",
          "Error message naming the field; no league created",
          len(boxes) == 1 and boxes[0][0] == "showerror" and app.inst is None, last_box()[2][:70])
app.v_n.set("8")
boxes.clear(); app.v_blackout.set("0.9"); app.generate()
check("Problem", "Generate with closure rate 0.9 (out of range)", "Error message; no league created",
      len(boxes) == 1 and app.inst is None, last_box()[2][:70])
app.v_blackout.set("0.04"); boxes.clear(); app.generate(); pump()
check("Problem", "Generate league with 8 teams, seed 1", "League of 8 teams, 14 rounds; both tables filled",
      app.inst is not None and app.inst.n == 8 and len(app.team_tree.get_children()) == 8
      and len(app.round_tree.get_children()) == 14 and not boxes,
      f"{app.inst.n} teams, {len(app.round_tree.get_children())} rounds listed")
first = app.inst.to_dict() if hasattr(app.inst, "to_dict") else None
next_path["v"] = str(TMP / "league_saved.json"); app.save_instance()
check("Problem", "Save this league (.json)", "JSON file written", Path(next_path["v"]).stat().st_size > 100,
      f"{Path(next_path['v']).stat().st_size} bytes")
app.v_n.set("12"); app.generate()
app.load(); pump()
check("Problem", "Load instance file (the file just saved)", "The 8-team league is restored",
      app.inst.n == 8, f"{app.inst.n} teams loaded")
bad = TMP / "not_an_instance.json"; bad.write_text('{"hello": 1}')
boxes.clear(); next_path["v"] = str(bad); app.load()
check("Problem", "Load a file that is not an instance", "Error 'Cannot load instance'; league unchanged",
      last_box()[1] == "Cannot load instance" and app.inst.n == 8, last_box()[1])
next_path["v"] = str(ROOT / "data/instances/league_n8_s1.json"); app.load(); pump()
check("Problem", "Load data/instances/league_n8_s1.json", "League league_n8_s1 loaded",
      app.inst.name == "league_n8_s1", app.inst.name)
shot("01_problem_tab")

# ------------------------------------------------------------------ Run tab
app.nb.select(1)
for var, name, val in [(app.v_budget, "Budget", "ten"), (app.v_pop, "Population size", "1"),
                       (app.v_mut, "Mutation rate", "1.5"), (app.v_cx, "Crossover rate", "-0.1"),
                       (app.v_ls, "Local-search probability", "2"), (app.v_seed, "Random seed", "x"),
                       (app.v_time, "Time limit", "0")]:
    old = var.get(); var.set(val); boxes.clear(); app.run_one()
    check("Run", f"Run with {name} = '{val}' (invalid)", f"Error message naming '{name}'; no run starts",
          len(boxes) == 1 and name in boxes[0][2] and idle(), last_box()[2][:70])
    var.set(old)
app.v_budget.set("2500"); app.v_time.set("1")
for algo in ALGORITHMS:
    app.v_algo.set(algo); boxes.clear(); app.run_one(); pump(until=idle)
    res = app.last
    ok = (res is not None and res["algorithm"] == SHORT[algo] and not boxes
          and res["evaluation"].H1_completeness == 0 and res["evaluation"].H2_team_clash == 0
          and "Penalty" in app.metrics.get("1.0", "end"))
    check("Run", f"Run {algo} on league_n8_s1", "Run finishes; metrics panel filled; schedule structurally valid",
          ok, f"penalty {res['evaluation'].penalty:.2f}, feasible {res['evaluation'].feasible}, {res['seconds']:.2f} s")
    if SHORT[algo] == "MA":
        shot("02_run_tab_ma_finished")
ga = ALGORITHMS[1]
app.v_algo.set(ga)
for m in METHODS:
    app.v_sel.set(m); boxes.clear(); app.run_one(); pump(until=idle)
    check("Run", f"GA with parent selection = {m}", "Run finishes with a structurally valid schedule",
          not boxes and app.last["params"]["selection"] == m and app.last["evaluation"].H1_completeness == 0,
          f"penalty {app.last['evaluation'].penalty:.2f}")
    if m == "roulette":
        shot("03_run_tab_ga_roulette")
app.v_sel.set("tournament"); app.v_perm.set("pmx"); app.run_one(); pump(until=idle)
check("Run", "GA with permutation crossover = pmx", "Run finishes", app.last["params"]["perm_crossover"] == "pmx",
      f"penalty {app.last['evaluation'].penalty:.2f}")
app.v_perm.set("ox")
a = app.last
app.v_seed.set("5"); app.run_one(); pump(until=idle); p1 = app.last["evaluation"].penalty
app.run_one(); pump(until=idle); p2 = app.last["evaluation"].penalty
check("Run", "Run the GA twice with the same seed (5)", "Identical penalty in both runs", p1 == p2, f"{p1:.4f} and {p2:.4f}")
app.v_seed.set("1")
app.v_mem.set(True); app.run_one(); pump(until=idle)
check("Run", "Tick 'Measure peak memory' and run the GA", "Metrics panel shows 'Peak memory'",
      "Peak memory" in app.metrics.get("1.0", "end"), f"{app.last['memory_mb']:.2f} MB")
app.v_mem.set(False)
app.v_budget.set("200000"); app.run_one()
pump(until=lambda: len(app.run_x) >= 5)
busy_state = (str(app.b_run["state"]), str(app.b_stop["state"]))
check("Run", "While a run is in progress", "Run button disabled, Stop button enabled, curve has points",
      busy_state == ("disabled", "normal") and len(app.run_x) >= 5, f"Run={busy_state[0]}, Stop={busy_state[1]}, {len(app.run_x)} points")
shot("04_run_tab_in_progress")
boxes.clear(); app.run_one()
check("Run", "Press Run while a run is in progress", "Warning 'Still running'", last_box()[1] == "Still running", last_box()[1])
t0 = time.time(); app.b_stop.invoke(); pump(until=idle)
check("Run", "Press Stop during a long run (budget 200,000)", "Run ends early and keeps the best schedule so far",
      "Stopped by the user" in app.metrics.get("1.0", "end") and time.time() - t0 < 10,
      f"stopped after {time.time() - t0:.1f} s, penalty {app.last['evaluation'].penalty:.2f}")
app.v_budget.set("2500")
app.v_algo.set(ALGORITHMS[0]); app.run_one(); pump(until=idle)
next_path["v"] = str(TMP / "schedule.csv"); app.export_schedule()
n_lines = len(Path(next_path["v"]).read_text().strip().split("\n"))
check("Run", "Export schedule (.csv)", "CSV with header + 56 matches (8 teams)", n_lines == 57, f"{n_lines} lines")
next_path["v"] = str(TMP / "summary.json"); app.export_summary()
js = json.loads(Path(next_path["v"]).read_text())
check("Run", "Export summary (.json)", "Valid JSON with algorithm, parameters and evaluation",
      js["algorithm"] == "MA" and "penalty" in js["evaluation"], f"keys: {', '.join(list(js)[:5])}")

# ------------------------------------------------------------------ Schedule tab
app.nb.select(2); pump()
n_all = len(app.sched_tree.get_children())
check("Schedule", "Open the Schedule tab after an MA run", "Table lists all 56 matches; title shows the penalty",
      n_all == 56 and "penalty" in app.sched_title.cget("text"), f"{n_all} rows")
app.v_team.set("Team C"); app._fill_schedule(); pump()
n_team = len(app.sched_tree.get_children())
check("Schedule", "Filter 'Show' = Team C", "Only the 14 matches of Team C are listed", n_team == 14, f"{n_team} rows")
app.v_team.set("All teams"); app._fill_schedule()
shot("05_schedule_tab")
next_path["v"] = str(TMP / "calendar.html"); app.export_html()
check("Schedule", "Open calendar in browser (.html)", "HTML file written and handed to the browser",
      Path(next_path["v"]).stat().st_size > 1000 and len(opened) == 1, f"{Path(next_path['v']).stat().st_size} bytes")
app.v_algo.set(ALGORITHMS[5]); app.nb.select(1); app.run_one(); pump(until=idle); app.nb.select(2); pump()
bad_rows = [i for i in app.sched_tree.get_children() if "bad" in app.sched_tree.item(i, "tags")]
check("Schedule", "Show the baseline schedule (has hard violations)", "Violating matches are marked red with the rule name",
      len(bad_rows) > 0 and app.last["evaluation"].hard_total > 0,
      f"{len(bad_rows)} rows marked, {app.last['evaluation'].hard_total} hard violations")
shot("06_schedule_tab_violations")

# ------------------------------------------------------------------ Compare tab
app.nb.select(3)
for a in ALGORITHMS:
    app.cmp_vars[a].set(False)
app.cmp_vars[ALGORITHMS[0]].set(True)
boxes.clear(); app.run_compare()
check("Compare", "Run comparison with only one algorithm ticked", "Error 'Nothing to compare'",
      last_box()[1] == "Nothing to compare", last_box()[1])
for a in ALGORITHMS:
    app.cmp_vars[a].set(True)
app.v_runs.set("0"); boxes.clear(); app.run_compare()
check("Compare", "Runs per algorithm = 0", "Error message naming the field", len(boxes) == 1, last_box()[2][:60])
boxes.clear(); app.export_compare()
check("Compare", "Export table before any comparison", "Info 'Nothing to export'", last_box()[1] == "Nothing to export", last_box()[1])
app.v_runs.set("3"); boxes.clear(); app.run_compare(); pump(until=idle)
names = [r["algorithm"] for r in app.compare_rows]
check("Compare", "Run comparison: six algorithms, 3 runs each", "Table has six rows; three charts drawn; no error",
      len(names) == 6 and len(app.cmp_tree.get_children()) == 6 and not boxes and len(app.ax_c1.lines) >= 6,
      ", ".join(f"{r['algorithm']} {r['mean_penalty']:.1f}" for r in app.compare_rows))
shot("07_compare_tab")
next_path["v"] = str(TMP / "comparison.csv"); app.export_compare()
check("Compare", "Export table (.csv)", "CSV with header + six rows",
      len(Path(next_path["v"]).read_text().strip().split("\n")) == 7, "7 lines")
next_path["v"] = str(TMP / "comparison.png"); app.export_chart()
check("Compare", "Export chart (.png)", "PNG file written", Path(next_path["v"]).stat().st_size > 10000,
      f"{Path(next_path['v']).stat().st_size} bytes")
app.destroy()

# ------------------------------------------------------------------ write the log
env = (f"{platform.system()} {platform.release()}, Python {platform.python_version()}, Tk {tkinter.TkVersion}, "
       f"NumPy {numpy.__version__}, Matplotlib {matplotlib.__version__}")
with open(OUT / "gui_test_log.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
passed = sum(r["result"] == "PASS" for r in rows)
md = [f"# GUI test log", "", f"Date: {time.strftime('%Y-%m-%d %H:%M')}", f"Environment: {env}",
      f"Result: {passed} of {len(rows)} steps passed", "",
      "| ID | Tab | Step | Expected | Actual | Result |", "|---|---|---|---|---|---|"]
md += [f"| {r['id']} | {r['tab']} | {r['step']} | {r['expected']} | {r['actual'].replace('|', '/')} | {r['result']} |" for r in rows]
(OUT / "gui_test_log.md").write_text("\n".join(md) + "\n")
print(f"{passed} of {len(rows)} passed")
sys.exit(0 if passed == len(rows) else 1)
