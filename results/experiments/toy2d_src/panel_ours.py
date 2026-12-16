"""Ours next to the official-code learned baselines and the best training-free solver, per toy backbone, N = 4.
Same 2000 evaluation noises in every panel; W2 to true data (n = 10k, from the score JSONs) in each title.

python results/experiments/toy2d_src/panel_ours.py   (from the repo root, after run.sbatch and baselines.sbatch)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import backbones
import evaluate

HERE, N, LIM = Path(__file__).parent, 2000, 2.6
METHODS = dict(diffusion=("gits", "ld3", "gs"), flow=("dss", "bezier"))
CONTROL = dict(ours="N4_s123.json")


@torch.no_grad()
def panel(ax, backbone, folder: Path, method: str, ours: bool) -> None:
    if method == "ipndm":
        sample = evaluate.sampler(backbone, None, "ipndm", 4)[0]
    else:
        sample = evaluate.sampler(backbone, str(folder / CONTROL.get(method, f"{method}.ctl.json")), None, None)[0]
    y = sample(*backbone.eval_inputs(torch.arange(N))).cpu()
    w2 = json.loads((folder / f"{method}.json").read_text())["w2"]
    ax.scatter(y[:, 0], y[:, 1], s=1, c="#B85400" if ours else "#273067")
    ax.set_title(f"{'Ours' if ours else method}  W2 {w2:.3f}", fontsize=9, fontweight="bold" if ours else "normal")
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    rows = [(ds, model) for ds in backbones.TOY_DATASETS for model in ("diffusion", "flow")]
    cols = 2 + max(len(m) for m in METHODS.values())
    fig, axes = plt.subplots(len(rows), cols, figsize=(2.6 * cols, 2.6 * len(rows)))
    for i, (ds, model) in enumerate(rows):
        name = f"toy_{ds}_{model}"
        backbone = backbones.load(name)
        for ax in axes[i]:
            ax.axis("off")
        for j, method in enumerate(("ours",) + METHODS[model] + ("ipndm",)):
            axes[i, j].axis("on")
            panel(axes[i, j], backbone, HERE / name, method, method == "ours")
        axes[i, 0].set_ylabel(f"{ds}\n{model}", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "panel_ours.png", dpi=110)


if __name__ == "__main__":
    main()
