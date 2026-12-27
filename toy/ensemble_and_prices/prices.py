"""O2: exact prices of the solver pins on Gaussian data N(mu, Sigma), in the eigenbasis of Sigma (the solver commutes with rotations).

D is affine, v(x, s) = s / (lam + s^2) (x - mu) per eigen-direction, so the sample is exactly Gaussian: mean m, standard deviations g (per direction).
Costs against the data itself: w2 = |m - mu|^2 + sum (g - sqrt(lam))^2; mmd = MMD^2 with kernel exp(-|x-y|^2 / 2h^2), h^2 = tr Sigma.
MMD^2 is evaluated as a sum of non-negative terms, so it keeps full relative precision when it is tiny.

Start noise: prior "edm" is x_0 ~ N(0, sigma_0^2 I). Its mean misses the exact marginal N(mu, Sigma + sigma_0^2 I) by mu, and every solver with
eps = 0, c = 1 maps x_0 - mu by one gain G(lam) per direction, so with g = sqrt(lam) the mean error is mu sqrt(lam) / sigma_0: a floor no NFE removes.
Prior "exact" starts from the exact marginal and has no such floor.

One task = (prior, d, cost, NFE, space): restarts of Levenberg-Marquardt on the residual form, then trust-region Newton with the exact Hessian.
  python prices.py run --out DIR --workers W [--restarts 5]     then     python prices.py analyse --out DIR
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
from torch.func import grad, hessian, jacfwd

from solver import FREED, RELAXATIONS, SIGMA_0, Family, rollout, start_grid

NFES, COSTS, DIMS = (2, 3, 4, 6, 8), ("w2", "mmd"), (2, 64)
G_TOL, TIGHT = 1e-10, 1e-8  # gradient norm; predicted remaining relative decrease (Newton decrement / cost)
SATURATED = 1e-22


def data(d: int):
    """(mu, lam)."""
    if d == 2:
        return torch.tensor([1.0, -0.5]), torch.tensor([1.0, 0.05])
    return 0.5 * torch.randn(d, generator=torch.Generator().manual_seed(0)), torch.logspace(-3, 0, d)


def phi(x):
    """exp(x) - 1 - x without cancellation."""
    small = x.abs() < 0.3
    y = torch.where(small, x, torch.zeros_like(x))
    s = torch.zeros_like(x)
    for i in range(18, 1, -1):
        s = (s + 1 / math.factorial(i)) * y
    big = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, s * y, torch.expm1(big) - big)


def log1p_over(t):
    """log(1 + t) / t for t >= 0."""
    small = t < 1e-3
    y = torch.where(small, t, torch.zeros_like(t))
    big = torch.where(small, torch.ones_like(t), t)
    return torch.where(small, 1 - y / 2 + y ** 2 / 3 - y ** 3 / 4 + y ** 4 / 5 - y ** 5 / 6, torch.log1p(big) / big)


class Problem:
    def __init__(self, d: int, cost: str, n: int, space: str, prior: str = "edm"):
        self.fam, self.cost_name, self.prior = Family(n, space), cost, prior
        self.mu, self.lam = data(d)
        self.h2 = float(self.lam.sum())
        self.shift, self.var = torch.zeros_like(self.mu), self.lam  # target: mean mu + shift, variances var (the data; gauss_predictions.py: the teacher)

    def moments(self, th):
        """(mean - mu, signed standard deviations) of x_N. Rows of the state: the image of 0 and of sigma_0 e_i (linear part)."""
        p, mu, lam = self.fam.unpack(th), self.mu, self.lam
        x0 = torch.stack([torch.zeros_like(mu), torch.full_like(mu, SIGMA_0)] if self.prior == "edm" else [mu, (SIGMA_0 ** 2 + lam).sqrt()])
        shift = torch.stack([mu, torch.zeros_like(mu)])  # the linear part does not see mu
        x = rollout(p, x0, lambda x, s: s / (lam + s ** 2) * (x - shift))
        return x[0] - mu, x[1]

    def _terms(self, th):
        dm, g = self.moments(th)
        dm = dm - self.shift
        if self.cost_name == "paired":  # target = teacher endpoint from the same noise: a signed standard deviation
            return dm, g - self.var.sqrt()
        if self.cost_name == "w2":
            return dm, g.abs() - self.var.sqrt()
        p, q, h2 = g ** 2 / self.h2, self.var / self.h2, self.h2
        var = 1 + p + q
        m2 = dm ** 2 / (h2 * var)
        lk = -0.5 * (torch.log(var).sum() + m2.sum())                       # log E k(x, y), x ~ sample, y ~ data
        a = 0.5 * (torch.log1p((q - p) / (1 + 2 * p)).sum() + m2.sum())     # log E k(x, x') - lk
        b = 0.5 * (torch.log1p((p - q) / (1 + 2 * q)).sum() + m2.sum())     # log E k(y, y') - lk
        u = (p - q) / ((1 + 2 * p) * (1 + 2 * q)).sqrt()
        return lk, a, b, u, dm / (h2 * var).sqrt()

    def cost(self, th):
        t = self._terms(th)
        if self.cost_name != "mmd":
            return (t[0] ** 2).sum() + (t[1] ** 2).sum()
        lk, a, b, u, m = t
        return lk.exp() * (0.5 * torch.log1p(u ** 2).sum() + (m ** 2).sum() + phi(a) + phi(b))

    def residual(self, th):
        t = self._terms(th)
        if self.cost_name != "mmd":
            return torch.cat(t)
        lk, a, b, u, m = t
        root = lambda x: x * (phi_over(x)).sqrt()  # noqa: E731  sign(x) sqrt(phi(x))
        return (lk / 2).exp() * torch.cat([u * (0.5 * log1p_over(u ** 2)).sqrt(), m, root(a)[None], root(b)[None]])


def phi_over(x):
    """phi(x) / x^2."""
    small = x.abs() < 0.3
    y = torch.where(small, x, torch.zeros_like(x))
    s = torch.zeros_like(x)
    for i in range(18, 2, -1):
        s = (s + 1 / math.factorial(i)) * y
    big = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, s + 0.5, (torch.expm1(big) - big) / big ** 2)


def newton_decrement(g, H):
    """(0.5 g' |H|^+ g in the diagonal scaling of H, smallest scaled eigenvalue)."""
    D = H.diagonal().abs().clamp_min(1e-300).sqrt()
    e, V = torch.linalg.eigh(H / D[:, None] / D)
    y = V.T @ (g / D)
    keep = e.abs() > 1e-13 * e.abs().max()
    return float(0.5 * (y[keep] ** 2 / e[keep].abs()).sum()), float(e[0])


def inside(prob, th):
    """Round-off guard: levels in [1e-5, 800], every other coordinate below 1e3 (beyond that the closed form loses digits and the cost can be cheated)."""
    lv = th[: prob.fam.n - 1]
    first = [th[prob.fam.block[f]] for f in ("tau_rule", "tau_step") if f in prob.fam.block]
    return bool(((lv > math.log(1e-5)) & (lv < math.log(800.0))).all()) and float(th.abs().max()) < 1e3 and all(-9 < float(t) < math.log(10.0) for t in first)


def minimise(prob: Problem, th, lm_steps: int = 4000, newton_steps: int = 600):
    """Returns (theta, info). Accepts only decreases of the cost."""
    cost, res = prob.cost, prob.residual
    J = float(cost(th))
    jac = jacfwd(res)
    mu, D, stall = 1e-2, torch.zeros_like(th), 0
    it = 0
    for it in range(lm_steps):
        r, A = res(th), jac(th)
        D = torch.maximum(D, A.norm(dim=0)).clamp_min(1e-300)
        accepted = False
        for _ in range(12):
            M = torch.cat([A / D, math.sqrt(mu) * torch.eye(len(th))])
            step = torch.linalg.lstsq(M, torch.cat([-r, torch.zeros_like(th)])[:, None]).solution[:, 0] / D
            new = float(cost(th + step))
            if math.isfinite(new) and new < J and inside(prob, th + step):
                accepted = True
                break
            mu *= 4
        if not accepted:
            break
        stall = stall + 1 if (J - new) < 1e-11 * J else 0
        th, J, mu = th + step, new, max(mu / 5, 1e-15)
        if J < SATURATED or stall >= 30:
            break
    dg, H_fn = grad(cost), hessian(cost)
    lam, k = 1e-6, 0
    for k in range(newton_steps):
        if J < SATURATED:
            break
        g, H = dg(th), H_fn(th)
        S = H.diagonal().abs().clamp_min(1e-300).sqrt()
        e, V = torch.linalg.eigh(H / S[:, None] / S)
        y = V.T @ (g / S)
        accepted = False
        for _ in range(15):
            step = -(V @ (y / (e.abs() + lam))) / S
            new = float(cost(th + step))
            if math.isfinite(new) and new < J and inside(prob, th + step):
                accepted = True
                break
            lam *= 6
        if not accepted:
            break
        done = (J - new) < 1e-13 * J and lam < 1e-9
        th, J, lam = th + step, new, max(lam / 10, 1e-16)
        if done:
            break
    g, H = dg(th), H_fn(th)
    for _ in range(12):  # polish: Newton steps on the resolved subspace, below the round-off of the cost; kept while the gradient shrinks
        if J < SATURATED or float(g.norm()) < 1e-13:
            break
        S = H.diagonal().abs().clamp_min(1e-300).sqrt()
        e, V = torch.linalg.eigh(H / S[:, None] / S)
        best = None
        for cut in (1e-13, 1e-11, 1e-9, 1e-7, 1e-5):
            keep = e > cut * e[-1]
            t = th - V[:, keep] @ ((V.T @ (g / S))[keep] / e[keep]) / S
            gn, new = float(dg(t).norm()), float(cost(t))
            if inside(prob, t) and new <= J * (1 + 1e-11) and gn < 0.9 * float(g.norm()) and (best is None or gn < best[0]):
                best = (gn, t, new)
        if best is None:
            break
        th, J = best[1], best[2]
        g, H = dg(th), H_fn(th)
    dec, emin = newton_decrement(g, H)
    return th, dict(cost=J, grad=float(g.norm()), rel_decrement=dec / max(J, 1e-300), min_scaled_eig=emin, near_bound=not inside(prob, th * 1.02), lm_iters=it + 1, newton_iters=k + 1)


def run_one(task):
    torch.set_num_threads(1)
    prior, d, cost, n, space, restart = task
    t0, prob = time.time(), Problem(d, cost, n, space, prior)
    th, info = minimise(prob, prob.fam.euler(start_grid(n, restart)))
    start = float(prob.cost(prob.fam.euler(start_grid(n, restart))))
    return dict(prior=prior, d=d, cost_name=cost, nfe=n, space=space, restart=restart, start_cost=start, seconds=time.time() - t0, theta=th.tolist(), **info)


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(p, d, c, n, s, r) for n in reversed(NFES) for p in ("edm", "exact") for d in DIMS for c in COSTS for s in ("full_linear", "all_sums", "placement", "endpoint", "first_sum", "base")
             for r in range(args.restarts)]
    if args.quick:
        tasks = [t for t in tasks if t[3] in args.quick]
    with mp.get_context("spawn").Pool(args.workers) as pool, open(out / "o2_runs.jsonl", "w") as f:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 50 == 0:
                print(i, len(tasks), f"{r['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "analyse"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--quick", type=int, nargs="*")
    a = ap.parse_args()
    if a.mode == "run":
        run(a)
    else:
        import prices_analysis
        prices_analysis.main(Path(a.out))
