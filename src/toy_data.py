"""Synthetic 2-D datasets of the toy experiments (identical to the frozen results/experiments/toy2d generators)."""
import numpy as np
import torch
from sklearn.datasets import make_moons

DATASETS = ("moons", "eight_gaussians", "checkerboard", "two_spirals")


def sample(ds: str, n: int, seed: int | None = None) -> torch.Tensor:
    """n float32 points of dataset ds; seed=None draws from the global numpy RNG."""
    rng = np.random if seed is None else np.random.RandomState(seed)
    if ds == "moons":
        x, _ = make_moons(n, noise=0.06, random_state=seed)
        x = (x - np.array([0.5, 0.25])) / np.array([0.87, 0.5])
    elif ds == "eight_gaussians":  # 8 Gaussians on a circle of radius 2, std 0.1
        k = rng.randint(0, 8, n)
        th = 2 * np.pi * k / 8
        x = 2.0 * np.stack([np.cos(th), np.sin(th)], 1) + 0.1 * rng.randn(n, 2)
    elif ds == "checkerboard":  # FFJORD checkerboard (4x4 alternating unit squares), scaled from [-4, 4]^2 to [-2, 2]^2
        x1 = rng.rand(n) * 4 - 2
        x2_ = rng.rand(n) - rng.randint(0, 2, n) * 2
        x2 = x2_ + (np.floor(x1) % 2)
        x = np.stack([x1, x2], 1)
    elif ds == "two_spirals":  # FFJORD 2spirals, scaled by 0.65 to fit the plotting window
        m = n // 2
        t = np.sqrt(rng.rand(m)) * 540 * (2 * np.pi) / 360
        d1 = np.stack([-np.cos(t) * t + rng.rand(m) * 0.5, np.sin(t) * t + rng.rand(m) * 0.5], 1)
        x = np.concatenate([d1, -d1]) / 3 + rng.randn(2 * m, 2) * 0.1
        x = 0.65 * x[rng.permutation(2 * m)]
    else:
        raise ValueError(ds)
    return torch.tensor(x, dtype=torch.float32)
