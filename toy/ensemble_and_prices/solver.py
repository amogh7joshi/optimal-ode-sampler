"""The solver family of Directive O with its pins as switches (float64, NFE = N calls, noise level sigma, sigma_0 = 80).

    x_{k+1} = (1 + eps_k) x_k + sum_{j <= k} b_kj v(x~_j, tau_j),   v(x, s) = (x - D(x, s)) / s,   sample = x_N,
    b_kj = (sigma_{k+1} - sigma_k) w_kj,   sum_j w_kj = 1 + rho_k,
    x~_j = x_j and tau_j = sigma_j, except the first call: x~_0 = c x_0 at tau_0.
Base pins: sigma_N = SIGMA_MIN, tau_0 = sigma_0 and c = 1, rho = 0, eps = 0. Every coordinate is dimensionless and 0 at its pin.

theta = [log sigma_1..sigma_{N-1} | w_kj, j < k (the diagonal follows from the row sum) | freed coordinates], where the freed block is
  endpoint   : log(sigma_N / SIGMA_MIN)
  placement  : log(tau_0 / sigma_0), log c
  placement_analytic: log(tau_0 / sigma_0) with c = tau_0 / sigma_0, the analytic rule D(x_0, sigma_0) = 0 for the query point
  analytic_first    : log(tau / sigma_0): a call-free step x_0 -> (tau / sigma_0) x_0 (D = 0), then the base solver with N calls from tau
  first_sum  : rho_0
  all_sums   : rho_0..rho_{N-1}
  full_linear: rho_0..rho_{N-1}, eps_0..eps_{N-1}
full_linear is the whole linear rule sum_j a_kj x_j + sum_j b_kj v_j: every x_j lies in the span of x_0 and earlier v's, so (diagonal a, free b)
already reaches every update of the full (a, b) rule with non-zero noise coefficients; the off-diagonal a_kj are redundant and stay 0.
"""
import math

import torch

torch.set_default_dtype(torch.float64)
SIGMA_0, SIGMA_MIN = 80.0, 0.002
FREED = dict(base=(), endpoint=("end",), placement=("tau", "c"), first_sum=("rho0",), all_sums=("rho",), full_linear=("rho", "eps"),
             positions=("end", "tau", "c"), placement_analytic=("tau_rule",), analytic_first=("tau_step",))
RELAXATIONS = ("endpoint", "placement", "first_sum", "all_sums", "full_linear")


def rho_grid(n: int, rho: float = 7.0) -> torch.Tensor:
    """EDM grid sigma_0..sigma_N ending at SIGMA_MIN."""
    i = torch.arange(n + 1) / n
    return (SIGMA_0 ** (1 / rho) + i * (SIGMA_MIN ** (1 / rho) - SIGMA_0 ** (1 / rho))) ** rho


def start_grid(n: int, restart: int) -> torch.Tensor:
    """Standard starts: restart 0 EDM rho = 7, restart 1 uniform in log sigma, others EDM grids with a random rho in [3, 15] and jittered levels."""
    if restart == 0:
        return rho_grid(n)
    if restart == 1:
        return torch.logspace(math.log10(SIGMA_0), math.log10(SIGMA_MIN), n + 1)
    g = torch.Generator().manual_seed(1000 * n + restart)
    s = rho_grid(n, 3 + 12 * float(torch.rand(1, generator=g)))
    s[1:-1] = (s[1:-1] * torch.exp(0.3 * torch.randn(n - 1, generator=g))).clamp(2 * SIGMA_MIN, SIGMA_0 / 1.05).sort(descending=True)[0]
    return s


class Family:
    def __init__(self, n: int, space: str):
        self.n, self.space = n, space
        pairs = [(k, j) for k in range(n) for j in range(k)]
        self.W = torch.zeros(len(pairs), n, n)
        for i, (k, j) in enumerate(pairs):  # basis: w_kj up, w_kk down
            self.W[i, k, j], self.W[i, k, k] = 1.0, -1.0
        self.names = [f"log_sigma_{k}" for k in range(1, n)] + [f"w_{k}{j}" for k, j in pairs]
        self.n_shared = len(self.names)
        self.block = {}
        for f in FREED[space]:
            new = [f"{f}_{k}" for k in range(n)] if f in ("rho", "eps") else [f]
            self.block[f] = slice(len(self.names), len(self.names) + len(new))
            self.names += new
        self.size = len(self.names)

    def euler(self, grid: torch.Tensor) -> torch.Tensor:
        """Euler weights on a grid; the freed coordinates start at their pins."""
        th = torch.zeros(self.size)
        th[: self.n - 1] = grid[1:-1].log()
        return th

    def unpack(self, th: torch.Tensor) -> dict:
        """theta [..., P] -> sigma [..., N+1], b [..., N, N], eps [..., N], tau0, c [...]."""
        n, batch = self.n, th.shape[:-1]
        get = lambda f, m: th[..., self.block[f]] if f in self.block else th.new_zeros(*batch, m)  # noqa: E731
        s0 = th.new_full((*batch, 1), SIGMA_0)
        sigma = torch.cat([s0, th[..., : n - 1].exp(), SIGMA_MIN * get("end", 1).exp()], -1)
        rule, step = get("tau_rule", 1), get("tau_step", 1)
        sigma = torch.cat([sigma[..., :1] * step.exp(), sigma[..., 1:]], -1)
        eps = get("eps", n)
        if "tau_step" in self.block:
            eps = torch.cat([step.exp() - 1, eps[..., 1:]], -1)
        rho = torch.cat([get("rho0", 1), th.new_zeros(*batch, n - 1)], -1) if "rho0" in self.block else get("rho", n)
        w = torch.einsum("...p,pkj->...kj", th[..., n - 1: self.n_shared], self.W) + torch.diag_embed(1 + rho)
        return dict(sigma=sigma, b=(sigma[..., 1:] - sigma[..., :-1])[..., None] * w, eps=eps,
                    tau0=SIGMA_0 * (get("tau", 1) + rule + step)[..., 0].exp(), c=(get("c", 1) + rule + step)[..., 0].exp(), rho=rho, w=w)


def rollout(p: dict, x0: torch.Tensor, velocity, states: bool = False):
    """x0 [..., M, d] with the batch dimensions of p; velocity(x, level [...]) -> [..., M, d]. Returns x_N, or the list x_1..x_N."""
    e = lambda t: t[..., None, None]  # noqa: E731
    x, vs, out = x0, [], []
    for k in range(p["b"].shape[-1]):
        vs.append(velocity(e(p["c"]) * x0, p["tau0"]) if k == 0 else velocity(x, p["sigma"][..., k]))
        x = e(1 + p["eps"][..., k]) * x
        for j, v in enumerate(vs):
            x = x + e(p["b"][..., k, j]) * v
        out.append(x)
    return out if states else x
