"""Does the training cost keep falling over the 1,500 steps? Mean logged batch loss (MMD / its start value; every 25 steps) per
250-step window and run of the 2d logs: share of runs whose last window (1250-1500) is above their window 250-500. Writes loss_drift.csv."""
import csv
import re
import statistics as st
from pathlib import Path

E = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/converged_reruns")
rows = []
for f in sorted((E / "logs").glob("*.log")):
    m = re.match(r"(sit|edm2)_(\d)steps_mmd_(.+)_seed(\d+)", f.stem)
    loss = {int(a): float(b) for a, b in re.findall(r"step (\d+) loss (\S+)", f.read_text())}
    w = [st.mean(v for k, v in loss.items() if a < k <= a + 250) for a in range(0, 1500, 250)]
    rows.append(dict(model=m[1], nfe=int(m[2]), arm=m[3], seed=m[4], **{f"w{250 * i}": x for i, x in enumerate(w)}))
with open(E / "loss_drift.csv", "w", newline="") as f:
    c = csv.DictWriter(f, list(rows[0])); c.writeheader(); c.writerows(rows)
for model in ("sit", "edm2"):
    for n in (4, 6, 8):
        for arm in sorted({r["arm"] for r in rows}) + ["ALL"]:
            g = [r for r in rows if r["model"] == model and r["nfe"] == n and arm in (r["arm"], "ALL")]
            if g:
                print(f"{model} N{n} {arm:19s}", " ".join(f"{st.mean(r[f'w{a}'] for r in g):.3f}" for a in range(0, 1500, 250)),
                      f"| last window above window 250-500 in {sum(r['w1250'] > r['w250'] for r in g)}/{len(g)} runs")
