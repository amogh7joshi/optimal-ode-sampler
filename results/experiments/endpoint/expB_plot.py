"""Exp B readout: FID-10k and the training objective (DINOv2 MMD vs the bank, mean of 10 batches of 32) of the accurate
reference solver stopped at each sigma (raw state), one panel per model; conventional endpoint and the learned A1 endpoints
(mean over seeds) at NFE 4/10/16 marked. Writes expB.csv and plot_expB_fid_mmd.png.

python results/experiments/endpoint/expB_plot.py   (from the repo root)
"""
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

E = Path(__file__).parent
CONV = dict(edm2=0.002, sit=1e-5)
rows_a = list(csv.DictReader(open(E / "rows.csv")))
out, fig = [], plt.figure(figsize=(11, 7.5))
for col, m in enumerate(("edm2", "sit")):
    res = json.loads((E / "expB" / f"{m}_val10k" / "results.json").read_text())
    pts = sorted((r for r in res["rows"].values() if r["kind"] == "x at sigma"), key=lambda r: r["sigma"])
    for r in res["rows"].values():
        out.append(dict(model=m, solver=f"{res['reference']['solver']} {res['reference']['steps']} steps", output=r["kind"], sigma=r["sigma"],
                        t=r["t"], nfe=r["nfe_x"], fid10k=r["fid"], fd_dinov2_10k=r["fd_dinov2"], mmd_mean=r["mmd_mean"], mmd_std=r["mmd_std"]))
    s = [max(r["sigma"], 1e-5) for r in pts]
    learned = {n: statistics.mean(float(r["sigma_N"]) for r in rows_a if r["model"] == m and r["nfe"] == str(n) and r["variant"] == "A1") for n in (4, 10, 16)}
    for row, (key, lab) in enumerate((("fid", "FID-10k"), ("mmd_mean", "MMD (training objective)"))):
        ax = fig.add_subplot(2, 2, 1 + col + 2 * row)
        ax.plot(s, [r[key] for r in pts], "o-", color="#273067")
        if key == "mmd_mean":
            sem = [r["mmd_std"] / len(range(r["mmd_batches"])) ** 0.5 for r in pts]
            ax.fill_between(s, [r[key] - e for r, e in zip(pts, sem)], [r[key] + e for r, e in zip(pts, sem)], color="#273067", alpha=0.15, lw=0)
        ax.axvline(CONV[m], color="gray", ls="--", lw=1, label=f"conventional {CONV[m]:g}")
        for n, c in zip((4, 10, 16), ("#B85400", "#D9822B", "#E8B04A")):
            ax.axvline(learned[n], color=c, lw=1.5, label=f"learned NFE {n}: {learned[n]:.3f}")
        ax.set_xscale("log")
        ax.set_xlabel("terminal sigma")
        ax.set_ylabel(lab)
        ax.set_title(f"{m}: {res['reference']['solver']} {res['reference']['steps']} steps, raw state at sigma", fontsize=9)
        ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(E / "plot_expB_fid_mmd.png", dpi=120)
with open(E / "expB.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print(len(out), "rows")
