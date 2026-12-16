"""Baseline solvers as tableaus.

Multistep solvers only combine the noise and past network outputs linearly. Running their official code on basis
vectors (noise -> e_0, k-th network output -> e_{k+1}) therefore reads off the exact tableau, and every method is
sampled by the same rollout as ours.
"""
import sys
from typing import Callable

import numpy as np
import torch

import backbones

ADAMS = {1: [1], 2: [3 / 2, -1 / 2], 3: [23 / 12, -16 / 12, 5 / 12], 4: [55 / 24, -59 / 24, 37 / 24, -9 / 24]}


class Tracer:
    """Stand-in network that records each evaluation point and answers with a new basis vector."""

    def __init__(self, nfe: int):
        self.nfe, self.points, self.sigmas = nfe, [], []
        self.noise = self.basis(0)

    def basis(self, i: int) -> torch.Tensor:
        return torch.eye(self.nfe + 1, dtype=torch.float64)[i].view(1, -1, 1, 1)

    def clean(self, u: torch.Tensor, sigma: float) -> torch.Tensor:
        self.points.append(u)
        self.sigmas.append(float(sigma))
        return self.basis(len(self.points))

    def tableau(self, final: torch.Tensor, sigma_end: float) -> tuple[np.ndarray, np.ndarray]:
        rows = torch.stack([p.flatten() for p in self.points + [final]]).double().numpy()
        a = np.array(self.sigmas + [sigma_end])
        assert len(a) == self.nfe + 1 and np.allclose(rows[:, 0], a, rtol=1e-5, atol=1e-6), "not a linear VE solver"
        return a, rows[:, 1:]


def flow_tableau(method: str, nfe: int, a0: float) -> tuple[np.ndarray, np.ndarray]:
    """ab1..ab4, dpmpp2m and unipc3 on uniform flow time, in x_t = t * clean + (1 - t) * noise."""
    net, t = Tracer(nfe), np.arange(nfe + 1) / nfe

    def clean(x: torch.Tensor, k: int) -> torch.Tensor:
        return net.clean(x / t[k] if k else a0 * x, (1 - t[k]) / t[k] if k else a0)

    x, past = net.noise, []
    if method.startswith("ab"):
        for k in range(nfe):
            past.insert(0, (clean(x, k) - x) / (1 - t[k]))
            x = x + sum(c * v for c, v in zip(ADAMS[min(int(method[2]), k + 1)], past)) / nfe
    elif method == "dpmpp2m":
        for k in range(nfe):
            past.insert(0, clean(x, k))
            d = past[0]
            if 1 < k < nfe - 1:
                d = d + np.log(odds(t[k + 1]) / odds(t[k])) / np.log(odds(t[k]) / odds(t[k - 1])) / 2 * (past[0] - past[1])
            keep = (1 - t[k + 1]) / (1 - t[k])
            x = keep * x + (t[k + 1] - keep * t[k]) * d
    elif method == "unipc3":
        from diffusers import UniPCMultistepScheduler  # slow import, only needed here

        scheduler = UniPCMultistepScheduler(use_flow_sigmas=True, flow_shift=1.0, prediction_type="flow_prediction", solver_order=3, final_sigmas_type="zero", lower_order_final=True)
        scheduler.set_timesteps(nfe)
        t = 1 - scheduler.sigmas.double().numpy()
        for k, step in enumerate(scheduler.timesteps):
            x = scheduler.step(-(clean(x, k) - x) / (1 - t[k]), step, x).prev_sample
    else:
        raise ValueError(method)
    return net.tableau(x, 0.0)


def odds(t: float) -> float:
    return t / (1 - t)


def edm_tableau(method: str, nfe: int) -> tuple[np.ndarray, np.ndarray]:
    """euler, ipndm, dpmpp2m, dpmpp3m and unipc3 from the official diff-sampler code on the EDM rho-7 grid."""
    sys.path.insert(0, str(backbones.THIRD_PARTY / "diff-sampler" / "diff-solvers-main"))
    import solver_utils
    import solvers

    solvers.dynamic_thresholding_fn = solver_utils.dynamic_thresholding_fn = lambda x0: x0
    net = Tracer(nfe)

    def denoiser(x: torch.Tensor, sigma: torch.Tensor, class_labels: None = None) -> torch.Tensor:
        return net.clean(x, float(sigma))

    denoiser.sigma_min, denoiser.sigma_max = 0.002, 80.0
    official: dict[str, tuple[Callable, dict]] = dict(
        euler=(solvers.euler_sampler, {}),
        ipndm=(solvers.ipndm_sampler, dict(max_order=4)),
        dpmpp2m=(solvers.dpm_pp_sampler, dict(max_order=2, predict_x0=True, lower_order_final=True)),
        dpmpp3m=(solvers.dpm_pp_sampler, dict(max_order=3, predict_x0=True, lower_order_final=True)),
        unipc3=(solvers.unipc_sampler, dict(max_order=3, predict_x0=True, lower_order_final=True, variant="bh2")),
    )
    sampler, options = official[method]
    grid = solver_utils.get_schedule(nfe + 1, 0.002, 80.0, device="cpu", schedule_type="polynomial", schedule_rho=7).double()
    x = sampler(denoiser, net.noise, class_labels=None, num_steps=nfe + 1, sigma_min=0.002, sigma_max=80.0, afs=False, t_steps=grid, **options)
    return net.tableau(x, 0.002)


def baseline(method: str, nfe: int, backbone: backbones.Backbone) -> tuple[torch.Tensor, torch.Tensor]:
    """(a, B) of a baseline for this backbone."""
    flow = isinstance(backbone, backbones.LatentFlow)
    a, B = flow_tableau(method, nfe, backbone.a0) if flow else edm_tableau(method, nfe)
    return tuple(torch.tensor(v, dtype=torch.float32, device=backbone.device) for v in (a, B))
