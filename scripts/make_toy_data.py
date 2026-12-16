"""Write the training splits and reference sets of the 2-D toy backbones (CPU is enough).

python scripts/make_toy_data.py [--datasets moons ...] [--models flow diffusion]

data/training/toy_<ds>_<model>/ holds calib_s123 / calib_s124 / calib_s125 / val / test (noise [n, 2], label None, ref =
Heun-128 teacher on the rho-7 grid from that noise) and bank.pt (teacher samples [20000, 2]). Noise seeds (torch.randn
generator): calib_s123 2 (n 20000, the toy's pool), calib_s124 22 and calib_s125 23 (n 20000), val 11 (n 5000), test 12
(n 10000), bank 31 (n 20000).
data/references/toy_<ds>/data.pt holds true data: exact = sample(10000, seed 201), sliced = sample(100000, 401),
floor_exact = sample(10000, 301), floor_sliced = sample(100000, 501).
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import backbones
import tableau
import toy_data

SPLITS = dict(calib_s123=(2, 20000), calib_s124=(22, 20000), calib_s125=(23, 20000), val=(11, 5000), test=(12, 10000))
BANK = (31, 20000)


@torch.no_grad()
def teacher(backbone: backbones.Backbone, seed: int, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Unit noise and the Heun-128 samples from it."""
    noise = torch.randn(n, 2, generator=torch.Generator().manual_seed(seed))
    grid = torch.tensor(backbone.grid(128), dtype=torch.float32)
    ref = [tableau.heun(lambda u, s: backbone.denoise(u, s, None), z.to(backbone.device), grid).cpu() for z in noise.split(backbone.sample_batch)]
    return noise, torch.cat(ref)


def main(datasets: list[str], models: list[str]) -> None:
    for ds in datasets:
        folder = backbones.DATA / "references" / f"toy_{ds}"
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(dict(exact=toy_data.sample(ds, 10000, 201), sliced=toy_data.sample(ds, 100000, 401),
                        floor_exact=toy_data.sample(ds, 10000, 301), floor_sliced=toy_data.sample(ds, 100000, 501)), folder / "data.pt")
        for model in models:
            backbone = backbones.load(f"toy_{ds}_{model}")
            backbone.data.mkdir(parents=True, exist_ok=True)
            for split, (seed, n) in SPLITS.items():
                noise, ref = teacher(backbone, seed, n)
                torch.save(dict(noise=noise, label=None, ref=ref), backbone.data / f"{split}.pt")
            torch.save(teacher(backbone, *BANK)[1], backbone.data / "bank.pt")
            print(backbone.name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(toy_data.DATASETS), choices=toy_data.DATASETS)
    ap.add_argument("--models", nargs="+", default=["flow", "diffusion"], choices=["flow", "diffusion"])
    main(**vars(ap.parse_args()))
