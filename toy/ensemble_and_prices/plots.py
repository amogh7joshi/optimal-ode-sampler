"""Figures of Directive O. python plots.py ensemble --out DIR reads the O1 JSONs, writes the CSV and the figures."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 170})
RELAX = dict(endpoint=("Free endpoint", BLUE, "o"), placement=("First-call placement", ORANGE, "s"), first_sum=("Free first-row sum", AQUA, "^"),
             all_sums=("Free row sums", YELLOW, "D"), full_linear=("Full linear rule", MAGENTA, "v"))
OBJECTIVE = dict(paired=("Paired MSE", BLUE), trajectory=("Trajectory MSE", ORANGE), mmd=("MMD", AQUA), energy=("Energy distance", YELLOW))
TARGET = dict(ring8="Ring of 8 modes", uneven3="3 uneven modes")
COST = dict(w2="Squared 2-Wasserstein", mmd="MMD²")
PRIOR = dict(edm="start N(0, σ₀²I)", exact="start from the exact marginal")


def price_figures(table, out):
    t64 = [r for r in table if r["d"] == 64]
    cols = [("first", "First-order, 1% move"), ("value", "Second-order, exact Hessian"), ("gauss", "Second-order, Gauss-Newton")]
    for prior in ("edm", "exact"):
        fig, ax = plt.subplots(2, 3, figsize=(11, 7.2), sharey="row", layout="constrained")
        for i, cost in enumerate(COST):
            t = [r for r in t64 if r["prior"] == prior and r["cost"] == cost and r["realized_rel"] > 1e-6]
            y = np.array([r["realized"] / r["base_cost"] for r in t])
            for j, (k, title) in enumerate(cols):
                a = ax[i, j]
                x = np.array([max(r[k] / r["base_cost"], 1e-9) for r in t])
                lim = [min(x.min(), y.min()) / 10, max(x.max(), y.max()) * 10]
                a.plot(lim, lim, color="#999999", lw=1, zorder=1)
                for r, u, v in zip(t, x, y):
                    a.scatter(u, v, s=42, color=RELAX[r["relaxation"]][1], marker=RELAX[r["relaxation"]][2], edgecolor="white", lw=0.8, zorder=3)
                    a.annotate(str(r["nfe"]), (u, v), xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK2)
                a.set(xscale="log", yscale="log", title=title if i == 0 else "", ylim=(y.min() / 2, y.max() * 2), xlim=(x.min() / 2, x.max() * 2))
                if i == 1:
                    a.set_xlabel("Predicted decrease / base cost")
            ax[i, 0].set_ylabel(f"{COST[cost]}\nRealized decrease / base cost")
        fig.legend(handles=[Line2D([], [], marker=m, color=c, ls="", ms=7, label=n) for n, c, m in RELAX.values()], loc="outside lower center", ncols=5)
        fig.suptitle(f"Predicted and realized decrease of the optimal cost, d = 64, {PRIOR[prior]} (labels: NFE; line: equal)", fontsize=11)
        fig.savefig(out / f"fig3_predicted_vs_realized_{prior}.png")
        plt.close(fig)
    fig, ax = plt.subplots(2, 2, figsize=(9.5, 7), sharex=True, sharey=True, layout="constrained")
    for i, cost in enumerate(COST):
        for j, prior in enumerate(PRIOR):
            a = ax[i, j]
            for q, (s, (name, c, m)) in enumerate(RELAX.items()):
                t = sorted((r for r in t64 if (r["prior"], r["cost"], r["relaxation"]) == (prior, cost, s) and not r["violation"]), key=lambda r: r["nfe"])
                a.plot([r["nfe"] + 0.09 * (q - 2) for r in t], [100 * r["realized_rel"] for r in t], color=c, marker=m, ms=7, lw=2, mec="white", mew=0.8, label=name)
            a.set(title=f"{COST[cost]}, {PRIOR[prior]}", xticks=[2, 3, 4, 6, 8])
            if i == 1:
                a.set_xlabel("NFE")
            if j == 0:
                a.set_ylabel("Realized decrease (% of base cost)")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    fig.suptitle("Realized decrease of the optimal cost, d = 64 (failed optimizations, relaxed above base, are left out)", fontsize=11)
    fig.savefig(out / "fig4_realized_vs_nfe.png")
    plt.close(fig)


# ---------------------------------------------------------------- O1
METRICS = dict(sliced_w2="Sliced W2 to data", coverage="Mode coverage", between="Mass between modes", precision="Precision (k = 3)", recall="Recall (k = 3)")
SWITCH = dict(base="Base", endpoint="Free endpoint", placement="First-call placement", positions="Placement + endpoint", first_sum="Free first-row sum",
              all_sums="Free row sums", full_linear="Full linear rule")


def ensemble(out):
    import torch
    runs, rows = {}, []
    for f in sorted(out.glob("o1_*.json")):
        d = json.load(open(f))
        for r in d["rows"]:
            rows.append(dict(target=d["target"], nfe=d["nfe"], objective=d["objective"], space=d["space"],
                             **{k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()}))
        if d["nfe"] is None:
            runs[d["target"], "ref"] = d
        else:
            runs[d["target"], d["nfe"], d["objective"], d["space"]] = d
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "o1_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    def values(d, m, kind="student"):
        """(mean over 3 noise / data draws of the selected restart, their sd, all restarts on draw 0)."""
        sel = [r[m] for r in d["rows"] if r["kind"] == kind and (kind != "student" or r["best"])]
        return np.mean(sel), np.std(sel, ddof=1), [r[m] for r in d["rows"] if kind == "student" and r["eval_seed"] == 0]

    summary = []
    for k, d in runs.items():
        for kind in (("teacher", "data") if k[1] == "ref" else ("student",)):
            s = dict(target=k[0], nfe="" if kind != "student" else k[1], method=kind if kind != "student" else k[2], space="" if kind != "student" else k[3])
            for m in METRICS:
                mean, sd, allr = values(d, m, kind)
                s.update({m: mean, f"{m}_eval_sd": sd})
                if allr:
                    s.update({f"{m}_restart_min": min(allr), f"{m}_restart_max": max(allr)})
            if kind == "student":
                h = np.array(d["history"])
                b = next(i for i, r in enumerate(d["rows"]) if r["best"])
                s.update(objective_value=h[-1, b], objective_restart_max=h[-1].max(), change_last_500=h[-1, b] / h[-6, b] - 1, paired_rmse=d["rows"][b]["paired_rmse"],
                         nonfinite_steps=d["nonfinite_steps"], **{q: d["rows"][b][q] for q in ("tau0", "c", "sigma", "rho", "eps")})
            summary.append(s)
    keys = list(dict.fromkeys(k for r in summary for k in r))
    with open(out / "o1_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(summary)

    for target in TARGET:
        load = lambda n: torch.load(out / "samples" / f"{target}_{n}.pt").numpy()  # noqa: E731
        lim = 5.6 if target == "ring8" else 5.2
        fig, ax = plt.subplots(4, 4, figsize=(10, 10.2), sharex=True, sharey=True, layout="constrained")
        for i, (o, (name, c)) in enumerate(OBJECTIVE.items()):
            for j, n in enumerate((None, 2, 3, 4)):
                x = load("teacher") if n is None else load(f"{n}steps_{o}_base")
                ax[i, j].scatter(*x.T, s=1.6, color="#777777" if n is None else BLUE, alpha=0.5, lw=0, rasterized=True)
                ax[i, j].set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", title=("Teacher (500 Heun)" if n is None else f"NFE {n}") if i == 0 else "")
                ax[i, j].tick_params(length=0, labelsize=7)
            ax[i, 0].set_ylabel(name, color=INK, fontsize=10)
        fig.suptitle(f"{TARGET[target]}: samples by training objective (rows) and NFE (columns)", fontsize=11)
        fig.savefig(out / f"fig1_samples_{target}.png")
        plt.close(fig)

    fig, ax = plt.subplots(2, 5, figsize=(15, 6), layout="constrained")
    for i, target in enumerate(TARGET):
        for j, (m, title) in enumerate(METRICS.items()):
            a = ax[i, j]
            for q, (o, (name, c)) in enumerate(OBJECTIVE.items()):
                for x, n in enumerate((2, 3, 4)):
                    mean, sd, allr = values(runs[target, n, o, "base"], m)
                    a.bar(x + 0.2 * (q - 1.5), mean, 0.18, color=c, label=name if x == 0 else None)
                    a.scatter([x + 0.2 * (q - 1.5)] * len(allr), allr, s=7, color=INK, lw=0, alpha=0.6, zorder=4)
            a.axhline(values(runs[target, "ref"], m, "teacher")[0], color=INK, lw=1.2, ls="--", label="Teacher")
            a.set(xticks=range(3), xticklabels=[2, 3, 4], title=title if i == 0 else "", xlabel="NFE" if i else "")
            a.grid(axis="x", visible=False)
        ax[i, 0].set_ylabel(TARGET[target], color=INK, fontsize=10)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    fig.suptitle("Held-out metrics, base solver family (bars: selected restart; dots: all 5 restarts)", fontsize=11)
    fig.savefig(out / "fig2_metrics.png")
    plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(12, 6.4), sharey=True, layout="constrained")
    for i, target in enumerate(TARGET):
        for j, m in enumerate(("precision", "recall", "between")):
            a = ax[i, j]
            for y, s in enumerate(SWITCH):
                for o, dy in (("mmd", -0.14), ("energy", 0.14)):
                    mean, sd, allr = values(runs[target, 3, o, s], m)
                    a.scatter(allr, [y + dy] * len(allr), s=14, facecolor="none", edgecolor=OBJECTIVE[o][1], lw=0.9, zorder=2)
                    a.scatter(mean, y + dy, s=52, color=OBJECTIVE[o][1], edgecolor="white", lw=0.8, zorder=3, label=OBJECTIVE[o][0] if y == 0 else None)
            a.axvline(values(runs[target, "ref"], m, "teacher")[0], color=INK, lw=1.2, ls="--", label="Teacher")
            a.set(yticks=range(len(SWITCH)), yticklabels=SWITCH.values(), title=METRICS[m] if i == 0 else "")
        ax[i, 0].invert_yaxis() if i == 0 else None
        ax[i, 0].set_ylabel(TARGET[target], color=INK, fontsize=10)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.suptitle("NFE 3: loosening one pin at a time (filled: selected restart; open: every restart)", fontsize=11)
    fig.savefig(out / "fig5_switches_nfe3.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["ensemble"]), ap.add_argument("--out", required=True)
    ensemble(Path(ap.parse_args().out))
