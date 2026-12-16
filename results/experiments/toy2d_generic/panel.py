"""4x2 (dataset x model) scatter panels: frozen toy2d ours (N=4) next to generic-src ours, W2 to true data in each title.

python results/experiments/toy2d_generic/panel.py   (from the repo root, after run.sbatch has written the controls)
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
import backbones
import tableau
from shooting import generate

HERE, FROZEN = Path(__file__).parent, ROOT / "results" / "experiments" / "toy2d"
DATASETS, MODELS, N = backbones.TOY_DATASETS, ("flow", "diffusion"), 2000


@torch.no_grad()
def generic_samples(name: str) -> torch.Tensor:
    backbone = backbones.load(name)
    a, B, _ = tableau.load(HERE / name / "N4_s123.json", backbone.device)
    return generate(backbone, a, B, *backbone.eval_inputs(torch.arange(N))).cpu()


def main() -> None:
    fig, axes = plt.subplots(len(DATASETS), 2 * len(MODELS), figsize=(16, 16))
    for i, ds in enumerate(DATASETS):
        frozen = json.loads((FROZEN / ds / "w2_results.json").read_text())
        for j, model in enumerate(MODELS):
            name = f"toy_{ds}_{model}"
            panels = [
                (torch.load(FROZEN / ds / "out" / f"{model}_ours.pt")["y"][:N], f"frozen {model}  W2 {frozen[model]['ours']['w2_data']['mean']:.3f}"),
                (generic_samples(name), f"generic {model}  W2 {json.loads((HERE / name / 'ours.json').read_text())['w2']:.3f}"),
            ]
            for k, (y, title) in enumerate(panels):
                ax = axes[i, 2 * j + k]
                ax.scatter(y[:, 0], y[:, 1], s=1)
                ax.set_title(f"{ds}: {title}", fontsize=9)
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(HERE / "panel.png", dpi=120)


if __name__ == "__main__":
    main()
