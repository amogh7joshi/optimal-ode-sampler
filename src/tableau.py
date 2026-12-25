"""Few-step sampler as a linear tableau over the denoiser outputs.

Stage k evaluates D_k = denoise(u_k, a_k) at u_k = a_k z + sum_{j<k} B[k, j] D_j, and the final state is
u_N = a_N z + sum_j B[N, j] D_j. The first noise level a_0 is fixed. The free controls are log a_1..a_N and the
entries of B below its sub-diagonal; the sub-diagonal follows from the row sums, sum_j B[k, j] = 1 - a_k / a_0. With end
given, a_N is held at that value (fixed endpoint) and only log a_1..a_{N-1} are free.
Fresh noise (optional, theta [N]): stage k >= 1 sees the noise a_k (cos theta_{k-1} z + sin theta_{k-1} xi_{k-1}) instead of a_k z,
xi_{k-1} unit noise independent of z and of the other stages; the noise level a_k is kept and theta = 0 is the deterministic
sampler. theta is free in Tableau(noise=theta_0).
Other samplers (the learned baselines) may evaluate stage k at a level s_k other than its noise coefficient a_k:
rollout, save and load take an optional s (default a[:N]).
"""
import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

try:
    from provenance import stamp
except ImportError:  # imported without src/ on sys.path: load the sibling file directly
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("provenance", __import__("pathlib").Path(__file__).with_name("provenance.py"))
    _prov = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_prov)
    stamp = _prov.stamp


class Tableau:
    """Trainable (a, B) pair."""

    def __init__(self, a: np.ndarray, B: np.ndarray, device: str = "cuda", end: float | None = None, noise: float | None = None):
        """end: hold the terminal level a_N fixed at this value (log a_N is then not a free coordinate; a[-1] is ignored).
        noise: learn the fresh-noise angles theta [N] (module doc) from this initial value; None: deterministic (theta None)."""
        n = len(a) - 1
        self.a0, self.end = float(a[0]), None if end is None else float(end)
        self.below = torch.ones(n + 1, n, device=device).tril(-2)
        self.sub = torch.ones(n + 1, n, device=device).tril(-1) - self.below
        self.log_a = torch.tensor(np.log(a[1:] if end is None else a[1:n]), dtype=torch.float32, device=device).requires_grad_()
        self.free_B = (torch.tensor(np.asarray(B), dtype=torch.float32, device=device) * self.below).requires_grad_()
        self.theta = None if noise is None else torch.full((n,), float(noise), device=device).requires_grad_()

    @property
    def params(self) -> list[torch.Tensor]:
        return [self.log_a, self.free_B]

    def build(self, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (a [N+1], B [N+1, N])."""
        parts = [self.log_a.new_full((1,), self.a0, dtype=dtype), self.log_a.to(dtype).exp()]
        a = torch.cat(parts if self.end is None else parts + [self.log_a.new_full((1,), self.end, dtype=dtype)])
        B = self.free_B.to(dtype) * self.below.to(dtype)
        return a, B + self.sub.to(dtype) * (1 - a / self.a0 - B.sum(1))[:, None]


def ddim(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First-order exponential integrator (DDIM / Euler) on a decreasing noise grid; the training initialisation."""
    n = len(grid) - 1
    B = np.zeros((n + 1, n))
    for k in range(n):
        ratio = grid[k + 1] / grid[k]
        B[k + 1] = ratio * B[k]
        B[k + 1, k] = 1 - ratio
    return np.asarray(grid, np.float64), B


def rollout(denoise: Callable, z: torch.Tensor, a: torch.Tensor, B: torch.Tensor, grad: bool = False, s: torch.Tensor | None = None,
            afs: bool = False, theta: torch.Tensor | None = None, xi: list[torch.Tensor] | None = None, query: tuple | None = None) -> torch.Tensor:
    """Run the tableau from unit noise z, stage k evaluating at level s[k] (default a[k]). With grad=True every network
    call is checkpointed. afs: stage 0 is the analytical first step (afs_denoise), so B.shape[1] - 1 network calls.
    theta [N], xi (N tensors like z): fresh noise of stages 1..N (module doc).
    query (C, level): the first call is made on C z at that level instead of a_0 z at s_0 (query_placement.py); later stages unchanged."""
    s = a if s is None else s
    assert theta is None or (xi is not None and not afs), "theta needs xi and no afs"
    outs = []
    for k in range(B.shape[1] + 1):
        u = a[k] * z if theta is None or k == 0 else a[k] * (theta[k - 1].cos() * z + theta[k - 1].sin() * xi[k - 1])
        for j, d in enumerate(outs):
            u = u + B[k, j] * d
        if k == B.shape[1]:
            return u
        if k == 0 and afs:
            outs.append(afs_denoise(u, s[0]))
            continue
        level = s[k]
        if k == 0 and query is not None:
            u, level = query[0] * z, query[1]
        outs.append(checkpoint(denoise, u, level, use_reentrant=False) if grad else denoise(u, level))


def fresh_noise(z: torch.Tensor, n: int) -> list[torch.Tensor]:
    """n unit-noise tensors like z, each sample's a deterministic function of its own z (generator seeded by its leading
    bits): a stochastic control is reproducible from the noise alone, independent of batching (evaluation and val)."""
    bits = z.reshape(len(z), -1)[:, :2].float().cpu().view(torch.int32).long()
    out = torch.empty((n, *z.shape), device=z.device, dtype=z.dtype)
    for i, seed in enumerate(((bits[:, 0] * 2654435761 + bits[:, 1]) % 2 ** 62).tolist()):
        out[:, i] = torch.randn((n, *z.shape[1:]), generator=torch.Generator(z.device).manual_seed(seed), device=z.device, dtype=z.dtype)
    return list(out)


def afs_denoise(u: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Analytical first step (Dockhorn et al. GENIE; diff-sampler `afs`): velocity d = u / sqrt(1 + sigma^2) instead of a network
    call, i.e. the denoiser output u - sigma d. No network evaluation."""
    return u - sigma * u / (1 + sigma ** 2).sqrt()


def heun(denoise: Callable, z: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Heun's second-order solver on the VE probability-flow ODE: the reference (teacher) sampler."""
    u = float(grid[0]) * z
    for k in range(len(grid) - 1):
        u = heun_step(denoise, u, float(grid[k]), float(grid[k + 1]))
    return u


def heun_step(denoise: Callable, u: torch.Tensor, s: float, s2: float) -> torch.Tensor:
    """One Heun step of the VE probability-flow ODE from level s to s2 (Euler if s2 = 0)."""
    d1 = (u - denoise(u, s)) / s
    u2 = u + (s2 - s) * d1
    d2 = (u2 - denoise(u2, s2)) / s2 if s2 > 0 else d1
    return u + (s2 - s) * 0.5 * (d1 + d2)


def save(path: str | Path, a: torch.Tensor, B: torch.Tensor, s: torch.Tensor | None = None, **meta) -> None:
    """Write a control JSON; the evaluation levels s are stored only when given."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    levels = {} if s is None else dict(s=s.tolist())
    Path(path).write_text(json.dumps(stamp(dict(meta, a=a.tolist(), B=B.tolist(), **levels)), indent=1))


def load(path: str | Path, device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Return (a, B, metadata) of a saved control; metadata["s"] (evaluation levels) and metadata["theta"] (fresh-noise
    angles) as tensors when saved."""
    meta = json.loads(Path(path).read_text())
    a, B = (torch.tensor(meta.pop(k), dtype=torch.float32, device=device) for k in ("a", "B"))
    for k in ("s", "theta"):
        if k in meta:
            meta[k] = torch.tensor(meta[k], dtype=torch.float32, device=device)
    return a, B, meta
