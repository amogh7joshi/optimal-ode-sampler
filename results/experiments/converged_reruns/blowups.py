"""Directive R2 step 3 (CPU): seeds whose FID-50k exceeds 1.5 x the median of their arm's three seeds (tracker/converged_reruns.csv, flagged
by collect.py). For each: blowups/<run>.json (final control, copied), <run>_loss.csv (batch loss every 25 steps from the training log, with
the arm's other seeds) and <run>_loss.png. Writes blowups/blowups.csv. Nothing is rerun."""
import csv
import json
import re
import shutil
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

E = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/converged_reruns")
(E / "blowups").mkdir(exist_ok=True)
runs = [r for r in csv.DictReader(open(E / "tracker/converged_reruns.csv")) if r["seed"] != "mean"]
out = []
for r in runs:
    if r["blow_up"] != "yes":
        continue
    arm = [q for q in runs if (q["model"], q["nfe"], q["arm"]) == (r["model"], r["nfe"], r["arm"])]
    name = lambda q: f"{q['model']}_{q['nfe']}steps_mmd_{q['arm']}_seed{q['seed']}"  # noqa: E731
    loss = {q["seed"]: {int(a): float(b) for a, b in re.findall(r"step (\d+) loss (\S+)", (E / f"logs/{name(q)}.log").read_text())} for q in arm}
    run, med = name(r), st.median(float(q["fid50k"]) for q in arm)
    shutil.copy(E / f"controls/{run}.json", E / f"blowups/{run}.json")
    with open(E / f"blowups/{run}_loss.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step"] + [f"seed{s}" + (" (blow-up)" if s == r["seed"] else "") for s in loss])
        w.writerows([k] + [v[k] for v in loss.values()] for k in loss[r["seed"]])
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for s, v in loss.items():
        k = sorted(v)
        smooth = [st.mean(v[j] for j in k[max(0, i - 3):i + 4]) for i in range(len(k))]
        bad = s == r["seed"]
        ax.plot(k, smooth, color="#c0392b" if bad else "#8a8f98", lw=1.8 if bad else 1.1, label=f"seed {s}, FID-50k {float(next(q for q in arm if q['seed'] == s)['fid50k']):.2f}")
    ax.set(xlabel="training step", ylabel="batch MMD / start value", title=run.replace("_mmd", "").replace("_", " ") + "  (7-point mean)")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(E / f"blowups/{run}_loss.png", dpi=130)
    plt.close(fig)
    c = json.loads((E / f"controls/{run}.json").read_text())
    df = c.get("denoiser_form", c)
    levels = (df.get("s") or df["a"])[: int(r["nfe"]) + bool(c.get("afs"))]
    out.append(dict(run=run, fid50k=float(r["fid50k"]), arm_median=med, ratio=float(r["fid50k"]) / med, heldout_mmd=float(r["heldout_mmd"]),
                    heldout_mmd_median=st.median(float(q["heldout_mmd"]) for q in arm), evaluation_levels=" ".join(f"{x:.3g}" for x in levels),
                    levels_decreasing=all(x > y for x, y in zip(levels, levels[1:])), last_step_loss_mean=st.mean(v for k, v in loss[r["seed"]].items() if k > 1250)))
with open(E / "blowups/blowups.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
for o in out:
    print({k: (round(v, 8) if isinstance(v, float) else v) for k, v in o.items()})
