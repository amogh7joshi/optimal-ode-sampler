"""Directive J4, seed check of S2 + AFS at 6 calls (CPU, from the training logs; nothing is retrained): training curve of the three seeds and where the first-call
level starts and ends. The level during training was not logged (the log has the loss and the last level a_N only). Writes check/seed_check.png."""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

E = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/uncond_autog")
START = (80 ** (1 / 7) + (0.002 ** (1 / 7) - 80 ** (1 / 7)) / 7) ** 7  # level 1 of the 7-interval rho-7 grid

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True, width_ratios=(2, 1))
for seed, color in zip((123, 124, 125), ("#257de0", "#00b894", "#e0453a")):
    name = f"edm2uncondautog_6steps_mmd_s2_afs_seed{seed}"
    curve = [(int(a), float(b)) for a, b in re.findall(r"step (\d+) loss ([\d.]+)", (E / f"logs/{name}.log").read_text())]
    c, fid = json.loads((E / f"controls/{name}.json").read_text()), json.loads((E / f"scores/{name}_50k.json").read_text())["fid"]
    left.plot(*zip(*curve), color=color, label=f"seed {seed}: FID {fid:.1f}")
    right.plot((0, 750), (START, c["a"][1]), "o--", color=color, lw=1)
    right.annotate(f"{c['a'][1]:.1f}", (750, c["a"][1]), xytext=(6, -3 if seed != 124 else 5), textcoords="offset points", color=color)
    late = [l for s, l in curve if s > 375]
    print(seed, "start level", round(START, 2), "end", round(c["a"][1], 3), "mean logged loss, second half", round(sum(late) / len(late), 4), "val MMD", c["val_cost"])
left.set(yscale="log", xlabel="training step", ylabel="training loss (MMD / its start value)", title="Training curve, every 25 steps")
left.legend(frameon=False)
right.axhline(80, color="#999999", lw=1, ls=":")
right.set(yscale="log", xlim=(-60, 900), xlabel="training step", ylabel="first-call noise level", title="First-call level: start and end only")
fig.savefig(E / "check/seed_check.png", dpi=150)
