"""Table and figure of the coupling gap (CPU): python collect.py OUT_DIR  -> tracker/coupling_gap.csv, coupling_gap.png, printed summary.

Rows: kind = run (one per model, NFE, arm, seed, n, repeat and space), mean and sd (over the seeds and repeats of an arm; the untrained base has repeats only).
model = gaussian: the check with known Delta (true_delta); its repeats share the arm's solver.
Beyond the directive's columns: shared_gap = paired_mse - w2sq_shared, moved_shared = share of points the shared-noise matching moves.
There is no floor-corrected W2^2: w2sq_indep minus the mean floor falls below a true lower bound, (sqrt(var x) - sqrt(var y))^2, on SiT.
"""
import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VALUES = ("paired_mse", "w2sq_indep", "w2sq_shared", "floor_teacher", "floor_sampler", "delta_hat", "delta_over_paired", "shared_gap", "moved_shared",
          "sampler_variance", "ot_cpu_s", "sample_gpu_s", "dino_gpu_s", "true_delta")
KEYS = ("kind", "model", "nfe", "arm", "seed", "n", "repeat", "space", "dim", "teacher_variance")
ARMS = dict(base=("Untrained Euler / DDIM start", "#6b6b6b"), paired_fixed=("Paired, fixed endpoint", "#257de0"), paired_free=("Paired, free endpoint", "#f47230"),
            mmd_fixed=("MMD, fixed endpoint", "#00b894"), mmd_free=("MMD, free endpoint", "#f2a600"), final=("Final sampler (MMD)", "#ee7fac"))


def load(out):
    rows = []
    floors = {m: json.loads((out / f"runs/floor_{m}.json").read_text()) for m in ("sit", "edm2")}
    look = {(m, r["space"], r["repeat"], r["n"]): r["floor_teacher"] for m, d in floors.items() for r in d["floors"]}
    for f in sorted(glob.glob(str(out / "runs/*steps_*.json"))):
        d = json.loads(Path(f).read_text())
        for r in d["rows"]:
            s, n = r["space"], r["n"]
            rows.append(dict(r, kind="run", model=d["model"], nfe=d["nfe"], arm=d["arm"], seed=d["seed"], dim=d["dim"][s], teacher_variance=floors[d["model"]]["teacher_variance"][s],
                             floor_teacher=look[d["model"], s, r["repeat"], n], sampler_variance=d["sampler_variance"][s],
                             sample_gpu_s=d["sample_gpu_s_per_8192"] * n / 8192, dino_gpu_s=d["dino_gpu_s_per_8192"] * n / 8192))
    for r in json.loads((out / "gaussian.json").read_text())["rows"]:
        arm = f"{r['cost']}_{r['endpoint']}" + ("_flipped" if r["flipped"] else "")
        rows.append(dict(r, kind="run", model="gaussian", arm=arm, seed=0, space="data", dim=64))
    return rows


def aggregate(rows):
    groups, out = defaultdict(list), []
    for r in rows:
        groups[r["model"], r["nfe"], r["arm"], r["space"], r["n"]].append(r)
    for (m, nfe, arm, s, n), q in groups.items():
        for kind, f in (("mean", np.mean), ("sd", lambda v: np.std(v, ddof=1))):
            out.append(dict(kind=kind, model=m, nfe=nfe, arm=arm, space=s, n=n, dim=q[0]["dim"], teacher_variance=q[0]["teacher_variance"], count=len(q),
                            **{k: float(f([r[k] for r in q])) for k in VALUES if k in q[0]}))
    return out


def figure(agg, path):
    A = {(r["kind"], r["model"], r["nfe"], r["arm"], r["space"], r["n"]): r for r in agg}
    ns, cells = sorted({r["n"] for r in agg}), [("sit", 4), ("sit", 6), ("edm2", 4), ("edm2", 6)]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b5b5", "text.color": "#222222", "axes.labelcolor": "#444444",
                         "xtick.color": "#444444", "ytick.color": "#444444"})
    fig, ax = plt.subplots(3, 4, figsize=(14, 10.5), layout="constrained", sharex=True, sharey="row")
    gauss = [r for r in agg if r["kind"] == "mean" and r["model"] == "gaussian" and "flipped" not in r["arm"]]
    line = [np.mean([r["delta_hat"] / r["teacher_variance"] for r in gauss if r["n"] == n]) for n in ns]
    for j, (m, nfe) in enumerate(cells):
        for i, s in enumerate(("latent", "dino")):
            a = ax[i, j]
            var = A["mean", m, nfe, "base", s, ns[0]]["teacher_variance"]
            a.axhline(0, color="#222222", lw=1)
            a.plot(ns, [-A["mean", m, nfe, "base", s, n]["floor_teacher"] / var for n in ns], color="#222222", ls="--", lw=1.6)
            a.fill_between(ns, *([f(A["mean", m, nfe, k, s, n]["floor_sampler"] for k in ARMS) * -1 / var for n in ns] for f in (max, min)), color="#9a9a9a", alpha=0.18, lw=0)
            a.plot(ns, line, color="#222222", ls=":", lw=1.8)
        for k, (_, c) in ARMS.items():
            for i, s in enumerate(("latent", "dino", "dino")):
                key = "shared_gap" if i == 2 else "delta_hat"
                R = [(A["mean", m, nfe, k, s, n], A["sd", m, nfe, k, s, n]) for n in ns]
                scale = [100 / u["paired_mse"] if i == 2 else 1 / u["teacher_variance"] for u, _ in R]
                ax[i, j].errorbar(ns, [u[key] * z for (u, _), z in zip(R, scale)], [v[key] * z for (_, v), z in zip(R, scale)], color=c, lw=2, marker="o", ms=6, mec="white", mew=1, elinewidth=1.2)
        ax[2, j].axhline(0, color="#222222", lw=1)
        ax[0, j].set_title(f"{'SiT' if m == 'sit' else 'EDM2'}, NFE {nfe}", fontsize=12)
        ax[2, j].set(xscale="log", xticks=ns, xlabel="Samples per set, n")
        ax[2, j].set_xticklabels([str(n) for n in ns])
        ax[2, j].minorticks_off()
        for a in ax[:, j]:
            a.grid(axis="y", color="#ececec", lw=0.8)
            a.set_axisbelow(True)
    ax[0, 0].set_ylabel("Latent space\nEstimated gap / teacher variance")
    ax[1, 0].set_ylabel("DINOv2 features\nEstimated gap / teacher variance")
    ax[2, 0].set_ylabel("DINOv2 features, same noise (reference)\nGain of re-matching, % of paired MSE")
    L = plt.Line2D
    h = [L([], [], color=c, lw=2, marker="o", ms=6, mec="white", label=t) for t, c in ARMS.values()]
    h += [L([], [], color="#222222", ls="--", lw=1.6, label="Perfect sampler (minus the teacher floor)"), plt.Rectangle((0, 0), 1, 1, color="#9a9a9a", alpha=0.25, lw=0, label="Minus the sampler floors (range over arms)"),
          L([], [], color="#222222", ls=":", lw=1.8, label="Gaussian check, true gap 0")]
    fig.legend(handles=h, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    rows = load(out)
    agg = aggregate(rows)
    (out / "tracker").mkdir(exist_ok=True)
    with open(out / "tracker/coupling_gap.csv", "w", newline="") as f:
        w = csv.DictWriter(f, [*KEYS, "count", *VALUES], extrasaction="ignore")
        w.writeheader()
        for r in agg + rows:
            w.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()})
    print(len(rows), "runs;", len(agg), "summary rows")
    for r in agg:
        if r["kind"] == "mean" and r["n"] == 8192:
            sd = next(q for q in agg if q["kind"] == "sd" and all(q[k] == r[k] for k in ("model", "nfe", "arm", "space", "n")))
            print(r["model"], r["nfe"], r["arm"], r["space"], r["count"], *(f"{k}={r[k]:.4g}" for k in ("paired_mse", "w2sq_indep", "floor_teacher", "floor_sampler", "sampler_variance", "delta_hat", "delta_over_paired", "shared_gap", "moved_shared") if k in r), f"sd_delta={sd['delta_hat']:.2g}")
    if {(r["model"], r["nfe"], r["arm"]) for r in rows} >= {(m, n, a) for m in ("sit", "edm2") for n in (4, 6) for a in ARMS}:
        figure(agg, out / "coupling_gap.png")
