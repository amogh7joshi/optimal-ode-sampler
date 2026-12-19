"""Stage 1 figures of Directive O from stage1.json and explore_gate.json: captured.png (captured gradient per basis against its random control,
registered norm), bands.png (gradient of each weight per radial band, t over the 10 independent batches, 3-seed mean)."""
import json

import matplotlib
import numpy as np

import collect_diagnostics as cd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, MUTED, BLUE, GREY = "#191919", "#666666", "#257de0", "#9c9c9c"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "text.color": INK, "axes.titlesize": 10, "axes.titlelocation": "left"})
R = json.loads((cd.E / "stage1.json").read_text())["results"]
X = json.loads((cd.E / "explore_gate.json").read_text())["trained_coordinates"]
NICE = dict(sit="SiT", edm2="EDM2", mmd="MMD", mse="paired MSE")
cells = [(n, o) for n in R for o in R[n]["123"] if o != "meta"]
title = lambda n, o: f"{NICE[cd.SOLVERS[n][0]]} NFE {cd.SOLVERS[n][1]}, {NICE[cd.SOLVERS[n][2]]}-trained\n{NICE[o]} gradient"  # noqa: E731

fig, axes = plt.subplots(1, len(cells), figsize=(2.6 * len(cells) + 1.4, 3.2), sharey=True, constrained_layout=True)
for ax, (n, o) in zip(axes, cells):
    for i, b in enumerate(cd.STRUCTURED):
        u, r = (cd.mean3([R[n][s][o]["b"]["bases"][b][k] for s in R[n]]) for k in ("U", "U_random"))
        base = r["value"]
        ax.errorbar(u["value"] / base, i, xerr=u["se"] / base, fmt="o", ms=7, color=BLUE, lw=2, label="structured basis" if i == 0 else None)
        ax.plot(1, i, "s", ms=7, color=GREY, label="random subspaces, same ranks" if i == 0 else None)
    ax.set_xscale("symlog", linthresh=1, linscale=0.6)
    ax.set_yticks(range(5), [b.replace("_", " × ") for b in cd.STRUCTURED])
    ax.invert_yaxis() if ax is axes[0] else None
    ax.set_title(title(n, o))
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
fig.supxlabel("captured squared gradient, relative to the random control (bars: 1 SE over 5 batch pairs)", fontsize=9, color=MUTED)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="outside lower right", ncols=2, fontsize=8)
fig.savefig(cd.E / "captured.png", dpi=160)

cmap = LinearSegmentedColormap.from_list("d", ["#257de0", "#f0f0f0", "#ec4647"])
fig, axes = plt.subplots(1, len(cells), figsize=(2.5 * len(cells) + 1, 6), constrained_layout=True)
for ax, (n, o) in zip(axes, cells):
    d = X[f"{n} {o} frequency8"]
    t = np.mean(d["batch_t"], 0)
    im = ax.imshow(t, cmap=cmap, vmin=-20, vmax=20, aspect="auto")
    ax.set_yticks(range(len(t)), [f"x{k + 1} ← v{j - 1}" for k, j in d["pairs"]])
    ax.set_xticks([0, 7], ["low", "high"])
    ax.set_title(title(n, o))
    for k in {k for k, _ in d["pairs"]} - {0}:
        ax.axhline([p[0] for p in d["pairs"]].index(k) - 0.5, color="white", lw=2)
fig.colorbar(im, ax=axes, shrink=0.5, label="t of dJ/du  (blue: cost falls if the weight grows; red: if it shrinks)")
fig.supxlabel("radial frequency band of the latent (8 bands)", fontsize=9, color=MUTED)
fig.savefig(cd.E / "bands.png", dpi=160)
