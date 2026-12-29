"""Re-matching certificate of the coupling gap (Directive Q2, CPU, no sampling): python rematch.py OUT_DIR -> tracker/coupling_rematch.csv, coupling_rematch.png

From the runs of run.py: rematch_gain G = paired_mse - w2sq_shared, the gain of exact OT over the same-noise pairing on one sample set (both from one cost
matrix, so 0 is exact when nothing moves). If the same-noise coupling were W2-optimal, G would be 0 in every sample; E[G] is a lower bound on the coupling gap.
strict = G > 1e-6 paired_mse. Rows: kind = run, mean, sd (over seeds and repeats). ot_cpu_s_indep: CPU seconds of the independent-set matching of the same size
(the shared matching was not timed separately).
"""
import csv
import sys
from pathlib import Path

import numpy as np

import collect
from collect import ARMS, plt

TOL = 1e-6
KEYS = ("kind", "model", "nfe", "arm", "seed", "n", "repeat", "space", "count")
VALUES = ("paired_mse", "w2sq_shared", "rematch_gain", "rematch_gain_over_paired", "strict", "moved_fraction", "true_delta", "ot_cpu_s_indep", "sample_gpu_s", "dino_gpu_s")


def table(out):
    runs = []
    for r in collect.load(out):
        g = r["shared_gap"]
        assert g >= 0 and (g > 0) == (r["moved_shared"] > 0)
        runs.append(dict(r, rematch_gain=g, rematch_gain_over_paired=g / r["paired_mse"], strict=float(g > TOL * r["paired_mse"]), moved_fraction=r["moved_shared"],
                         ot_cpu_s_indep=r["ot_cpu_s"], count=1))
    groups, agg = {}, []
    for r in runs:
        groups.setdefault((r["model"], r["nfe"], r["arm"], r["space"], r["n"]), []).append(r)
    for (m, nfe, arm, s, n), q in groups.items():
        for kind, f in (("mean", np.mean), ("sd", lambda v: np.std(v, ddof=1))):
            agg.append(dict(kind=kind, model=m, nfe=nfe, arm=arm, space=s, n=n, count=len(q), **{k: float(f([r[k] for r in q])) for k in VALUES if k in q[0]}))
    return runs, agg


def figure(agg, path):
    A = {(r["kind"], r["model"], r["nfe"], r["arm"], r["space"], r["n"]): r for r in agg}
    ns = sorted({r["n"] for r in agg})
    gauss = [r["rematch_gain_over_paired"] for r in agg if r["kind"] == "mean" and r["model"] == "gaussian" and "flipped" not in r["arm"]]
    assert max(gauss) == 0
    fig, ax = plt.subplots(2, 4, figsize=(14, 7.4), layout="constrained", sharex=True, sharey="row")
    for j, (m, nfe) in enumerate([("sit", 4), ("sit", 6), ("edm2", 4), ("edm2", 6)]):
        for i, s in enumerate(("latent", "dino")):
            a, zero = ax[i, j], []
            for k, (label, c) in ARMS.items():
                y, e = ([100 * A[kind, m, nfe, k, s, n]["rematch_gain_over_paired"] for n in ns] for kind in ("mean", "sd"))
                a.errorbar(ns, y, e, color=c, lw=2, marker="o", ms=6, mec="white", mew=1, elinewidth=1.2)
                zero += [k] * (max(y) == 0)
            a.axhline(0, color="#222222", ls="--", lw=1.4, zorder=5)
            if zero:
                a.text(0.12, 0.27, "Exactly 0 in every run:\n" + ("all six arms" if len(zero) == 6 else "all five trained arms"), transform=a.transAxes, fontsize=9.5, color="#444444", va="bottom")
            a.grid(axis="y", color="#ececec", lw=0.8)
            a.set_axisbelow(True)
        ax[0, j].set_title(f"{'SiT' if m == 'sit' else 'EDM2'}, NFE {nfe}", fontsize=12)
        ax[1, j].set(xscale="log", xticks=ns, xlabel="Samples per set, n")
        ax[1, j].set_xticklabels([str(n) for n in ns])
        ax[1, j].minorticks_off()
    ax[0, 0].set_ylabel("Latent space\nRe-matching gain, % of paired MSE")
    ax[1, 0].set_ylabel("DINOv2 features\nRe-matching gain, % of paired MSE")
    L = plt.Line2D
    fig.legend(handles=[L([], [], color=c, lw=2, marker="o", ms=6, mec="white", label=t) for t, c in ARMS.values()] + [L([], [], color="#222222", ls="--", lw=1.4, label="Gaussian control (gap 0): 0 in every run")],
               loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b5b5", "text.color": "#222222", "axes.labelcolor": "#444444"})
    runs, agg = table(out)
    with open(out / "tracker/coupling_rematch.csv", "w", newline="") as f:
        w = csv.DictWriter(f, [*KEYS, *VALUES], extrasaction="ignore")
        w.writeheader()
        for r in agg + runs:
            w.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()})
    figure(agg, out / "coupling_rematch.png")
    for s in ("latent", "dino", "data"):
        q = [r for r in runs if r["space"] == s and "flipped" not in r["arm"]]
        for n in (1024, 2048, 4096, 8192):
            v = [r for r in q if r["n"] == n]
            print(s, n, f"strict {sum(r['strict'] for r in v):.0f} of {len(v)}; positive {sum(r['rematch_gain'] > 0 for r in v)}")
        for fam in ("base", "paired", "mmd", "final"):
            v = [100 * r["rematch_gain_over_paired"] for r in agg if r["kind"] == "mean" and r["space"] == s and r["n"] == 8192 and r["arm"].startswith(fam) and "flipped" not in r["arm"]]
            if v:
                print(f"  {fam}: G / paired at 8192, over cells {min(v):.3g} to {max(v):.3g} %")
    print("CPU s per matching", {n: round(float(np.mean([r["ot_cpu_s_indep"] for r in runs if r["n"] == n])), 2) for n in (1024, 2048, 4096, 8192)})
