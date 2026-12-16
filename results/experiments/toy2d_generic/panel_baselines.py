"""Per toy backbone, frozen toy2d learned baselines (base.py re-implementations) next to the official-code ports
(src/learned_baselines.py), N = 4, W2 to true data in each title. Diffusion: gits, ld3, gs; flow: dss, bezier.

python results/experiments/toy2d_generic/panel_baselines.py   (from the repo root, after baselines.sbatch)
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

HERE, FROZEN = Path(__file__).parent, ROOT / "results" / "experiments" / "toy2d"
METHODS, N = dict(diffusion=("gits", "ld3", "gs"), flow=("dss", "bezier")), 2000


@torch.no_grad()
def generic_samples(backbone: backbones.Backbone, control: Path) -> torch.Tensor:
    sample = evaluate.sampler(backbone, str(control), None, None)[0]
    return sample(*backbone.eval_inputs(torch.arange(N))).cpu()


def main() -> None:
    rows = [(ds, model) for ds in backbones.TOY_DATASETS for model in ("diffusion", "flow")]
    cols = 2 * max(len(m) for m in METHODS.values())
    fig, axes = plt.subplots(len(rows), cols, figsize=(3 * cols, 3 * len(rows)))
    for i, (ds, model) in enumerate(rows):
        name, frozen = f"toy_{ds}_{model}", json.loads((FROZEN / ds / "w2_results.json").read_text())[model]
        backbone = backbones.load(name)
        for ax in axes[i]:
            ax.axis("off")
        for j, method in enumerate(METHODS[model]):
            panels = [
                (torch.load(FROZEN / ds / "out" / f"{model}_{method}.pt")["y"][:N], f"frozen  W2 {frozen[method]['w2_data']['mean']:.3f}"),
                (generic_samples(backbone, HERE / name / f"{method}.ctl.json"), f"official  W2 {json.loads((HERE / name / f'{method}.json').read_text())['w2']:.3f}"),
            ]
            for k, (y, title) in enumerate(panels):
                ax = axes[i, 2 * j + k]
                ax.axis("on")
                ax.scatter(y[:, 0], y[:, 1], s=1)
                ax.set_title(f"{ds} {model} {method}\n{title}", fontsize=8)
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(HERE / "panel_baselines.png", dpi=110)


if __name__ == "__main__":
    main()
