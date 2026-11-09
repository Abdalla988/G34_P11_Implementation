"""Statistics, tables and figures from the recorded experiment results.

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.

Reads  results/main_comparison/runs.csv, histories.jsonl, results/parameter_study/runs.csv
Writes results/analysis/*.csv|md and figures/*.png. Every figure is produced only from
those files; the source file is printed in each figure's footer.
Usage: PYTHONPATH=src python experiments/analyse.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from scipy.stats import mannwhitneyu     # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
ANA = RES / "analysis"
FIG.mkdir(exist_ok=True)
ANA.mkdir(parents=True, exist_ok=True)

# validated categorical palette (dataviz reference palette, slots 1-6, fixed order)
ALGOS = ["GA", "MA", "RandomSearch", "Backtracking", "Greedy", "Berger"]
COL = dict(zip(ALGOS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
LABEL = {"GA": "GA", "MA": "MA", "RandomSearch": "Random search", "Backtracking": "Backtracking",
         "Greedy": "Greedy", "Berger": "Berger table"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "legend.frameon": False})


def footer(fig, src):
    fig.text(0.01, -0.02, f"Data: {src}  |  AI-generated reference figure (tsched), not for "
             "submission", fontsize=7, color=INK2, ha="left", va="top")


def a12(x, y):
    """Vargha-Delaney A12: probability that a value from x is smaller (better) than y."""
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] < y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return (gt + 0.5 * eq) / (len(x) * len(y))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


# ------------------------------------------------------------------ main comparison
def main_comparison():
    df = pd.read_csv(RES / "main_comparison" / "runs.csv")
    df["feasible"] = df["feasible"].astype(str).str.lower() == "true"
    g = df.groupby(["n", "algorithm"])
    summ = g.agg(runs=("penalty", "size"), feasible_rate=("feasible", "mean"),
                 penalty_median=("penalty", "median"), penalty_mean=("penalty", "mean"),
                 penalty_sd=("penalty", "std"), hard_mean=("hard_total", "mean"),
                 rest_deficit_days=("S1_rest_deficit_days", "mean"),
                 rest_mismatch_days=("S2_rest_mismatch_days", "mean"),
                 slot_spread=("S3_slot_spread", "mean"), breaks=("S4_breaks", "mean"),
                 min_rest_h=("min_rest_hours", "mean"), seconds_mean=("seconds", "mean"),
                 evaluations_mean=("evaluations", "mean"),
                 delta_evaluations_mean=("delta_evaluations", "mean")).reset_index()
    summ["algorithm"] = pd.Categorical(summ["algorithm"], ALGOS)
    summ = summ.sort_values(["n", "algorithm"])
    summ.to_csv(ANA / "main_summary.csv", index=False, float_format="%.6g")

    # statistics: pooled over both instances per size, two-sided Mann-Whitney U
    tests = []
    for n in sorted(df.n.unique()):
        d = df[df.n == n]
        for a, b in (("MA", "GA"), ("GA", "RandomSearch"), ("MA", "RandomSearch")):
            x, y = d[d.algorithm == a].penalty.values, d[d.algorithm == b].penalty.values
            p = mannwhitneyu(x, y, alternative="two-sided").pvalue
            tests.append({"n": n, "comparison": f"{a} vs {b}", "n_a": len(x), "n_b": len(y),
                          "median_a": np.median(x), "median_b": np.median(y),
                          "median_improvement_pct": 100 * (np.median(y) - np.median(x)) /
                          np.median(y), "p_value": p, "A12_a_better": a12(x, y)})
        # per instance, MA vs GA (to show the effect is not one instance)
        for iseed in sorted(d.instance_seed.unique()):
            di = d[d.instance_seed == iseed]
            x, y = di[di.algorithm == "MA"].penalty.values, di[di.algorithm == "GA"].penalty.values
            p = mannwhitneyu(x, y, alternative="two-sided").pvalue
            tests.append({"n": n, "comparison": f"MA vs GA (instance s{iseed})", "n_a": len(x),
                          "n_b": len(y), "median_a": np.median(x), "median_b": np.median(y),
                          "median_improvement_pct": 100 * (np.median(y) - np.median(x)) /
                          np.median(y), "p_value": p, "A12_a_better": a12(x, y)})
    t = pd.DataFrame(tests)
    t["p_holm"] = holm(t.p_value.values)
    t.to_csv(ANA / "statistical_tests.csv", index=False, float_format="%.6g")

    # deterministic methods vs stochastic distributions: share of GA/MA runs they beat
    det = []
    for n in sorted(df.n.unique()):
        for iseed in sorted(df.instance_seed.unique()):
            d = df[(df.n == n) & (df.instance_seed == iseed)]
            for alg in ("Backtracking", "Greedy", "Berger"):
                v = d[d.algorithm == alg].penalty.values[0]
                row = {"n": n, "instance_seed": iseed, "method": alg, "penalty": v,
                       "feasible": bool(d[d.algorithm == alg].feasible.values[0])}
                for e in ("GA", "MA", "RandomSearch"):
                    row[f"share_of_{e}_runs_beaten"] = float((d[d.algorithm == e].penalty > v).mean())
                det.append(row)
    pd.DataFrame(det).to_csv(ANA / "deterministic_vs_stochastic.csv", index=False,
                             float_format="%.6g")

    sizes = sorted(df.n.unique())
    src = "results/main_comparison/runs.csv"

    # Fig 1 - penalty distributions per size (log scale)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.6), sharey=False)
    axes = axes.ravel()
    for ax, n in zip(axes, sizes):
        d = df[df.n == n]
        for i, alg in enumerate(ALGOS):
            v = d[d.algorithm == alg].penalty.values
            if len(v) > 2:
                bp = ax.boxplot(v, positions=[i], widths=0.55, patch_artist=True,
                                showfliers=True, medianprops={"color": INK, "lw": 1.4},
                                flierprops={"marker": "o", "ms": 3, "mfc": COL[alg],
                                            "mec": "white"})
                bp["boxes"][0].set(facecolor=COL[alg] + "55", edgecolor=COL[alg], lw=1.4)
                for k in ("whiskers", "caps"):
                    for line in bp[k]:
                        line.set(color=COL[alg], lw=1.2)
            else:
                ax.scatter([i] * len(v), v, s=46, marker="D", color=COL[alg],
                           edgecolor="white", linewidth=1.2, zorder=3)
        ax.set_yscale("log")
        ax.set_xticks(range(len(ALGOS)), [LABEL[a] for a in ALGOS], rotation=35, ha="right")
        ax.set_title(f"{n} teams ({len(d[d.algorithm == 'GA'])} runs per stochastic method)",
                     fontsize=10, loc="left")
        ax.axhline(1000, color=INK2, lw=0.8, ls=":")
        ax.text(5.45, 1000, "1 hard\nviolation", fontsize=7, color=INK2, va="bottom", ha="right")
    for ax in axes[::2]:
        ax.set_ylabel("Final penalty (log, lower is better)")
    fig.suptitle("Final penalty by method and league size (boxes: seeded runs; "
                 "diamonds: deterministic methods, one per instance)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    footer(fig, src)
    fig.savefig(FIG / "fig_penalty_by_method.png")
    plt.close(fig)

    # Fig 2 - feasibility rate
    fig, ax = plt.subplots(figsize=(9, 3.6))
    w = 0.13
    for i, alg in enumerate(ALGOS):
        rates = [summ[(summ.n == n) & (summ.algorithm == alg)].feasible_rate.values[0] * 100
                 for n in sizes]
        xs = np.arange(len(sizes)) + (i - 2.5) * (w + 0.01)
        ax.bar(xs, rates, width=w, color=COL[alg], label=LABEL[alg])
        for x, v in zip(xs, rates):
            if v < 99.5:                      # label only the bars that are not full
                ax.text(x, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5,
                        color=INK2)
    ax.set_xticks(range(len(sizes)), [f"{n} teams" for n in sizes])
    ax.set_ylabel("Runs with zero hard violations (%)")
    ax.set_ylim(0, 108)
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8.5)
    ax.set_title("Feasibility rate (GA, MA, random search: 30 runs per size; deterministic "
                 "methods: 2 instances per size)", fontsize=10.5, loc="left")
    fig.text(0.01, -0.12, f"Data: {src}  |  AI-generated reference figure (tsched), not for "
             "submission", fontsize=7, color=INK2, ha="left", va="top")
    fig.savefig(FIG / "fig_feasibility_rate.png")
    plt.close(fig)

    # Fig 3 - soft penalty components (means over all runs, feasible or not)
    comp = [("S1_rest_deficit_days", "Rest deficit (days)"),
            ("S2_rest_mismatch_days", "Rest mismatch (days)"),
            ("S3_slot_spread", "Slot-class spread"), ("S4_breaks", "Breaks")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4))
    axes = axes.ravel()
    for ax, (k, lab) in zip(axes, comp):
        for i, alg in enumerate(ALGOS):
            vals = [df[(df.n == n) & (df.algorithm == alg)][k].mean() for n in sizes]
            ax.plot(sizes, vals, marker="o", ms=5, lw=2, color=COL[alg], label=LABEL[alg],
                    markeredgecolor="white")
        ax.set_title(lab, fontsize=10, loc="left")
        ax.set_xticks(sizes)
        ax.set_xlabel("Teams")
    for ax in axes[::2]:
        ax.set_ylabel("Mean over runs")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Soft-constraint components by league size (mean of all runs)", fontsize=11,
                 x=0.01, ha="left")
    fig.tight_layout()
    footer(fig, src)
    fig.savefig(FIG / "fig_soft_components.png")
    plt.close(fig)

    # Fig 4 - runtime
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for alg in ALGOS:
        vals = [df[(df.n == n) & (df.algorithm == alg)].seconds.mean() for n in sizes]
        ax.plot(sizes, vals, marker="o", lw=2, color=COL[alg], label=LABEL[alg],
                markeredgecolor="white")
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.set_xlabel("Teams")
    ax.set_ylabel("Mean wall-clock time per run (s, log)")
    ax.set_title("Run time by league size", fontsize=11, loc="left")
    ax.legend(fontsize=8, ncol=2)
    footer(fig, src)
    fig.savefig(FIG / "fig_runtime.png")
    plt.close(fig)
    return df, summ, t


def convergence():
    rows = [json.loads(l) for l in open(RES / "main_comparison" / "histories.jsonl")]
    src = "results/main_comparison/histories.jsonl"
    sizes = sorted({r["n"] for r in rows})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6))
    axes = axes.ravel()
    for ax, n in zip(axes, sizes):
        for alg in ("RandomSearch", "GA", "MA"):
            hs = [r["history"] for r in rows if r["n"] == n and r["algorithm"] == alg and r["history"]]
            if not hs:
                continue
            xmax = max(h[-1].get("units", h[-1]["evaluations"]) for h in hs)
            grid = np.linspace(0, xmax, 120)
            curves = []
            for h in hs:
                xs = np.array([p.get("units", p["evaluations"]) for p in h], float)
                ys = np.array([p["best_penalty"] for p in h], float)
                idx = np.searchsorted(xs, grid, side="right") - 1
                curves.append(np.where(idx >= 0, ys[np.clip(idx, 0, None)], np.nan))
            c = np.array(curves)
            med = np.nanmedian(c, axis=0)
            q1, q3 = np.nanpercentile(c, 25, axis=0), np.nanpercentile(c, 75, axis=0)
            ax.plot(grid, med, color=COL[alg], lw=2, label=LABEL[alg])
            ax.fill_between(grid, q1, q3, color=COL[alg], alpha=0.18, lw=0)
        ax.set_yscale("log")
        ax.set_title(f"{n} teams", fontsize=10, loc="left")
        ax.set_xlabel("Evaluation units used")
    for ax in axes[::2]:
        ax.set_ylabel("Best penalty so far (log)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Convergence: median best penalty (line) and inter-quartile range (band), "
                 "30 runs per curve", fontsize=11, x=0.01, ha="left")
    for ax in axes[len(sizes):]:
        ax.set_visible(False)
    fig.tight_layout()
    footer(fig, src)
    fig.savefig(FIG / "fig_convergence.png")
    plt.close(fig)


def parameter_study():
    p = RES / "parameter_study" / "runs.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df["feasible"] = df["feasible"].astype(str).str.lower() == "true"
    s = df.groupby(["group", "config"], sort=False).agg(
        runs=("penalty", "size"), feasible_rate=("feasible", "mean"),
        penalty_median=("penalty", "median"), penalty_mean=("penalty", "mean"),
        penalty_sd=("penalty", "std"), breaks=("S4_breaks", "mean"),
        rest_deficit=("S1_rest_deficit_days", "mean"), seconds=("seconds", "mean"),
        generations=("generations", "mean")).reset_index()
    base = {"GA": df[df.config == "GA default"].penalty.values,
            "MA": df[df.config == "MA default"].penalty.values}
    pv, aa = [], []
    for _, r in s.iterrows():
        x = df[df.config == r.config].penalty.values
        if r.config in ("GA default", "MA default"):
            pv.append(np.nan)
            aa.append(np.nan)
        else:
            pv.append(mannwhitneyu(x, base[r.group], alternative="two-sided").pvalue)
            aa.append(a12(x, base[r.group]))
    s["p_vs_default"] = pv
    s["A12_vs_default"] = aa
    mask = ~np.isnan(np.array(pv, float))
    ph = np.full(len(pv), np.nan)
    ph[mask] = holm(np.array(pv, float)[mask])
    s["p_holm"] = ph
    s.to_csv(ANA / "parameter_study_summary.csv", index=False, float_format="%.6g")
    labels = list(s.config)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for i, lab in enumerate(labels):
        v = df[df.config == lab].penalty.values
        grp = s[s.config == lab].group.values[0]
        c = COL[grp]
        bp = ax.boxplot(v, positions=[i], vert=False, widths=0.6, patch_artist=True,
                        medianprops={"color": INK, "lw": 1.4},
                        flierprops={"marker": "o", "ms": 3, "mfc": c, "mec": "white"})
        bp["boxes"][0].set(facecolor=c + ("88" if "default" in lab else "40"), edgecolor=c, lw=1.4)
        for k in ("whiskers", "caps"):
            for line in bp[k]:
                line.set(color=c, lw=1.2)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Final penalty (log scale, lower is better)")
    ax.set_title("Parameter sensitivity on the 12-team instance (s1): one change at a time, "
                 "10 seeds each, 20,000 units", fontsize=11, loc="left")
    ax.text(1.0, -0.12, "Blue: GA variants; orange: MA variants; darker box = default",
            transform=ax.transAxes, ha="right", fontsize=8, color=INK2)
    footer(fig, "results/parameter_study/runs.csv")
    fig.savefig(FIG / "fig_parameter_study.png")
    plt.close(fig)
    return s


def tuned_comparison():
    """E3: GA and MA each with the mutation rate tuned on a separate instance."""
    p = RES / "tuned_comparison" / "runs.csv"
    if not p.exists():
        return None
    t = pd.read_csv(p)
    t["feasible"] = t["feasible"].astype(str).str.lower() == "true"
    e1 = pd.read_csv(RES / "main_comparison" / "runs.csv")
    e1["feasible"] = e1["feasible"].astype(str).str.lower() == "true"
    chosen = json.loads((RES / "tuned_comparison" / "chosen.json").read_text())
    rows = []
    for n in sorted(t.n.unique()):
        g = t[(t.n == n) & (t.algorithm == "GA-tuned")].penalty.values
        m = t[(t.n == n) & (t.algorithm == "MA-tuned")].penalty.values
        gd = e1[(e1.n == n) & (e1.algorithm == "GA")].penalty.values
        md = e1[(e1.n == n) & (e1.algorithm == "MA")].penalty.values
        rows.append({"n": n,
                     "GA_default_median": np.median(gd), "GA_tuned_median": np.median(g),
                     "MA_default_median": np.median(md), "MA_tuned_median": np.median(m),
                     "GA_tuned_feasible": t[(t.n == n) & (t.algorithm == "GA-tuned")].feasible.mean(),
                     "MA_tuned_feasible": t[(t.n == n) & (t.algorithm == "MA-tuned")].feasible.mean(),
                     "MA_vs_GA_tuned_reduction_pct": 100 * (np.median(g) - np.median(m)) / np.median(g),
                     "p_value": mannwhitneyu(m, g, alternative="two-sided").pvalue,
                     "A12_MA_better": a12(m, g),
                     "GA_tuned_seconds": t[(t.n == n) & (t.algorithm == "GA-tuned")].seconds.mean(),
                     "MA_tuned_seconds": t[(t.n == n) & (t.algorithm == "MA-tuned")].seconds.mean(),
                     "runs_each": len(g)})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p_value.values)
    out["GA_mutation_rate"] = chosen["GA"]["mutation_rate"]
    out["MA_mutation_rate"] = chosen["MA"]["mutation_rate"]
    out.to_csv(ANA / "tuned_comparison.csv", index=False, float_format="%.6g")
    tune = pd.read_csv(RES / "tuned_comparison" / "tuning.csv")
    tune.groupby(["algorithm", "mutation_rate"]).agg(
        runs=("penalty", "size"), median=("penalty", "median"), mean=("penalty", "mean"),
        feasible=("feasible", "mean")).reset_index().to_csv(ANA / "tuning_summary.csv",
                                                             index=False, float_format="%.6g")
    # figure: default vs tuned medians per size
    sizes = list(out.n)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    styles = [("GA_default_median", "GA default (mutation 0.02)", COL["GA"], "--", "o"),
              ("GA_tuned_median", f"GA tuned (mutation {chosen['GA']['mutation_rate']})", COL["GA"], "-", "s"),
              ("MA_default_median", "MA default (mutation 0.02)", COL["MA"], "--", "o"),
              ("MA_tuned_median", f"MA tuned (mutation {chosen['MA']['mutation_rate']})", COL["MA"], "-", "s")]
    for k, lab, c, ls, mk in styles:
        ax.plot(sizes, out[k], ls=ls, marker=mk, color=c, lw=2, ms=6, label=lab,
                markeredgecolor="white")
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.set_xlabel("Teams")
    ax.set_ylabel("Median final penalty (log)")
    ax.set_title("Effect of tuning the mutation rate (tuned on a separate instance)",
                 fontsize=11, loc="left")
    ax.legend(fontsize=8.5)
    footer(fig, "results/main_comparison/runs.csv and results/tuned_comparison/runs.csv")
    fig.savefig(FIG / "fig_tuned_vs_default.png")
    plt.close(fig)
    return out


def robustness():
    """GA versus MA under every scenario: settings (default, tuned) x delta accounting.

    Scenarios (MA side; the GA side is E1 default GA or E3 tuned GA):
      S1 default, delta 1/15 (E1)      S2 tuned, delta 1/15 (E3)
      S3 default, delta 1/4  (E4)      S4 tuned, delta 1/4  (E4)
      S5 tuned,  delta 1/40 (E5)
    Holm correction is applied across all scenario x size tests together. A size is
    classed 'MA better' or 'GA better' only when the Holm-adjusted p < 0.05.
    """
    e1 = pd.read_csv(RES / "main_comparison" / "runs.csv")
    e3 = pd.read_csv(RES / "tuned_comparison" / "runs.csv")
    parts = {"S1": ("default settings, delta 1/15 (E1)", e1[e1.algorithm == "MA"], "default"),
             "S2": ("tuned settings, delta 1/15 (E3)", e3[e3.algorithm == "MA-tuned"], "tuned")}
    c = RES / "conservative" / "runs.csv"
    if c.exists():
        c = pd.read_csv(c)
        parts["S3"] = ("default settings, delta 1/4 (E4)", c[c.algorithm == "MA-default-dc4"], "default")
        parts["S4"] = ("tuned settings, delta 1/4 (E4)", c[c.algorithm == "MA-tuned-dc4"], "tuned")
    u = RES / "accounting_upper" / "runs.csv"
    if u.exists():
        parts["S5"] = ("tuned settings, delta 1/40 (E5)", pd.read_csv(u), "tuned")
    ga = {"default": e1[e1.algorithm == "GA"], "tuned": e3[e3.algorithm == "GA-tuned"]}
    rows = []
    for key, (lab, ma, gkind) in parts.items():
        for n in sorted(ma.n.unique()):
            x = ma[ma.n == n]
            y = ga[gkind][ga[gkind].n == n]
            fx = x.feasible.astype(str).str.lower().eq("true")
            fy = y.feasible.astype(str).str.lower().eq("true")
            rows.append({"scenario": key, "description": lab, "n": n,
                         "MA_median": x.penalty.median(), "GA_median": y.penalty.median(),
                         "reduction_pct": 100 * (y.penalty.median() - x.penalty.median()) / y.penalty.median(),
                         "p_value": mannwhitneyu(x.penalty, y.penalty, alternative="two-sided").pvalue,
                         "A12_MA_better": a12(x.penalty.values, y.penalty.values),
                         "MA_feasible": fx.mean(), "GA_feasible": fy.mean(),
                         "MA_seconds": x.seconds.mean(), "GA_seconds": y.seconds.mean(),
                         "MA_delta_evals": x.delta_evaluations.mean(), "runs_each": len(x)})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p_value.values)
    out["verdict"] = np.where(out.p_holm >= 0.05, "no significant difference",
                              np.where(out.A12_MA_better > 0.5, "MA better", "GA better"))
    out.to_csv(ANA / "robustness.csv", index=False, float_format="%.6g")
    # figure: A12 by size for each scenario
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    sty = {"S1": ("#eb6834", "--", "o"), "S2": ("#eb6834", "-", "s"), "S3": ("#6250d6", "--", "o"),
           "S4": ("#6250d6", "-", "s"), "S5": ("#1baf7a", "-", "D")}
    for key in parts:
        d = out[out.scenario == key]
        col, ls, mk = sty[key]
        ax.plot(d.n, d.A12_MA_better, ls=ls, marker=mk, color=col, lw=2, ms=6,
                label=f"{key}: {parts[key][0]}", markeredgecolor="white")
    ax.axhline(0.5, color=INK2, lw=1, ls=":")
    ax.text(out.n.min(), 0.515, "no difference (A12 = 0.5)", fontsize=8, color=INK2)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(sorted(out.n.unique()))
    ax.set_xlabel("Teams")
    ax.set_ylabel("A12: P(MA run better than GA run)")
    ax.set_title("GA versus MA under different settings and delta-cost accounting", fontsize=11,
                 loc="left")
    ax.legend(fontsize=7.8, loc="lower left")
    footer(fig, "results/analysis/robustness.csv")
    fig.savefig(FIG / "fig_robustness_a12.png")
    plt.close(fig)
    return out


def write_markdown(summ, tests, ps):
    lines = ["# Analysis tables (generated by experiments/analyse.py)", "",
             "> PROVENANCE: AI-generated educational reference output. Not for submission.", "",
             "## Main comparison summary", "",
             summ.to_markdown(index=False, floatfmt=".2f"), "",
             "## Statistical tests (Mann-Whitney U, two-sided; Holm-adjusted)", "",
             tests.to_markdown(index=False, floatfmt=".4g"), ""]
    if ps is not None:
        lines += ["## Parameter study", "", ps.to_markdown(index=False, floatfmt=".4g"), ""]
    (ANA / "analysis_tables.md").write_text("\n".join(lines))


if __name__ == "__main__":
    df, summ, tests = main_comparison()
    convergence()
    ps = parameter_study()
    tc = tuned_comparison()
    cc = robustness()
    write_markdown(summ, tests, ps)
    if tc is not None:
        with open(ANA / "analysis_tables.md", "a") as f:
            f.write("\n## Tuned comparison (E3)\n\n" + tc.to_markdown(index=False, floatfmt=".4g") + "\n")
        print(tc.to_string())
    if cc is not None:
        with open(ANA / "analysis_tables.md", "a") as f:
            f.write("\n## GA versus MA robustness (E1, E3, E4, E5)\n\n" + cc.to_markdown(index=False, floatfmt=".4g") + "\n")
        print(cc.to_string())
    print(summ.to_string())
    print(tests.to_string())
    if ps is not None:
        print(ps.to_string())
