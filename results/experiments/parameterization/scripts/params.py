"""Three coordinate systems for the same family of N-step samplers of a flow model.

All of them map to one strictly causal weight matrix W [N, N] (lower triangular, diagonal included) and share the rollout
    x_{k+1} = x_k + sum_{j<=k} W[k, j] v_j,    t_{k+1} = t_k + sum_{j<=k} W[k, j],    t_0 = 0,
so only the map from trainable parameters to W differs. Each has N (N + 1) / 2 parameters.

hc    log step sizes h_k and velocity coefficients c[k, j] (j < k), with c[k, k] = 1 - sum_{j<k} c[k, j]; W[k, j] = h_k c[k, j]
w     the entries of W themselves; a projection after each update keeps every row sum positive
data  the project's current coordinates: log a_1..a_N with a = (1 - t) / t, and data-prediction weights B below the
      sub-diagonal, u_k = a_k z + sum_j B[k, j] D_j
"""
from typing import Callable

import torch
from torch.utils.checkpoint import checkpoint

MIN_STEP, MAX_TIME = 1e-3, 1 - 1e-6
F64 = torch.float64


def times(W: torch.Tensor) -> torch.Tensor:
    """t_0..t_N."""
    return torch.cat([W.new_zeros(1), W.sum(1).cumsum(0)])


def tableau_to_w(a: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Data-prediction tableau (a_1..a_N, B rows 1..N summing to 1) -> velocity weights W."""
    n = len(a)
    t = torch.cat([a.new_zeros(1), 1 / (1 + a)])
    X = torch.cat([B.new_zeros(1, n), t[1:, None] * B])
    V = (torch.eye(n, dtype=a.dtype, device=a.device) - X[:-1]) / (1 - t[:-1, None])
    return torch.linalg.solve_triangular(V.T, (X[1:] - X[:-1]).T, upper=True).T.tril()


def w_to_tableau(W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of tableau_to_w."""
    n, t = len(W), times(W)
    X = [W.new_zeros(n)]
    V = []
    for k in range(n):
        V.append((torch.eye(n, dtype=W.dtype, device=W.device)[k] - X[k]) / (1 - t[k]))
        X.append(X[k] + W[k, :k + 1] @ torch.stack(V))
    return (1 - t[1:]) / t[1:], torch.stack(X[1:]) / t[1:, None]


def nearest_feasible(x: torch.Tensor, rows: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Orthogonal projection (by alternation) of the entries x, which add up to step sizes within each row of the 0/1
    matrix rows [N, entries], onto step sizes >= MIN_STEP and total time <= MAX_TIME."""
    moved = False
    for _ in range(100):
        excess = (x.sum() - MAX_TIME).clamp_min(0)
        x = x - excess / len(x)
        short = (MIN_STEP - rows @ x).clamp_min(0)
        x = x + (short / rows.sum(1)) @ rows
        if excess <= 1e-12 and short.max() <= 1e-12:
            return x, moved
        moved = True
    return x, moved


class HC:
    """Independent step sizes and velocity coefficients."""

    def __init__(self, W: torch.Tensor, lr: float):
        h = W.sum(1)
        self.off = torch.ones_like(W).tril(-1)
        self.params = [h.log().requires_grad_(), (W / h[:, None] * self.off).requires_grad_()]
        self.lrs = [0.05 * lr, 0.02 * lr]

    def weights(self) -> torch.Tensor:
        c = self.params[1] * self.off
        return self.params[0].exp()[:, None] * (c + torch.diag(1 - c.sum(1)))

    @torch.no_grad()
    def project(self) -> bool:
        h = self.params[0].exp()
        h, moved = nearest_feasible(h, torch.eye(len(h), dtype=h.dtype, device=h.device))
        if moved:
            self.params[0].copy_(h.log())
        return moved


class Direct:
    """The weight matrix itself."""

    def __init__(self, W: torch.Tensor, lr: float):
        self.low = torch.ones_like(W).tril()
        self.params, self.lrs = [W.clone().requires_grad_()], [lr]

    def weights(self) -> torch.Tensor:
        return self.params[0] * self.low

    @torch.no_grad()
    def project(self) -> bool:
        low = self.low.bool()
        W, row = self.weights(), low.nonzero()[:, 0]
        x, moved = nearest_feasible(W[low], torch.nn.functional.one_hot(row).T.to(W.dtype))
        if moved:
            W[low] = x
            self.params[0].copy_(W)
        return moved


class Data:
    """Current project coordinates in the limit a_0 -> infinity (t_0 = 0)."""

    def __init__(self, W: torch.Tensor, lr: float):
        a, B = w_to_tableau(W)
        self.off = torch.ones_like(W).tril(-1)
        self.params = [a.log().requires_grad_(), (B * self.off).requires_grad_()]
        self.lrs = [0.05 * lr, 0.02 * lr]

    def weights(self) -> torch.Tensor:
        B = self.params[1] * self.off
        return tableau_to_w(self.params[0].exp(), B + torch.diag(1 - B.sum(1)))

    def project(self) -> bool:
        return False


KINDS = dict(hc=HC, w=Direct, data=Data)


def euler(n: int, end: float, device: str = "cuda") -> torch.Tensor:
    """Uniform Euler stopping at t_N = end."""
    h = torch.full((n,), 1 / n, dtype=F64, device=device)
    h[-1] = end - (n - 1) / n
    return torch.diag(h)


def map_condition(sampler) -> float:
    """Condition number of d W / d theta over the free parameters, each scaled by its learning rate."""
    live = [m for m in (None if p.dim() == 1 else (sampler.low if isinstance(sampler, Direct) else sampler.off) for p in sampler.params)]
    J = []
    rows = torch.tril_indices(len(sampler.weights()), len(sampler.weights()))
    W = sampler.weights()[rows[0], rows[1]]
    for w in W:
        g = torch.autograd.grad(w, sampler.params, retain_graph=True, allow_unused=True)
        J.append(torch.cat([(torch.zeros_like(p) if q is None else q)[slice(None) if m is None else m.bool()].flatten() * lr for q, p, m, lr in zip(g, sampler.params, live, sampler.lrs)]))
    s = torch.linalg.svdvals(torch.stack(J))
    return float(s[0] / s[-1])


def rollout(velocity: Callable, z: torch.Tensor, W: torch.Tensor, grad: bool = False) -> torch.Tensor:
    """Shared velocity-form sampler; velocity(x, t) with t a scalar tensor."""
    t, W = times(W).float(), W.float()
    x, past = z, []
    for k in range(len(W)):
        past.append(checkpoint(velocity, x, t[k], use_reentrant=False) if grad else velocity(x, t[k]))
        x = x + sum(W[k, j] * v for j, v in enumerate(past))
    return x
