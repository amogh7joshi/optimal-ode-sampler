"""O1: paired versus distributional training of few-step solvers on 2-D Gaussian mixtures with the exact denoiser.

Teacher: Heun, 500 steps on the EDM rho = 7 grid, x_0 ~ N(0, sigma_0^2 I). Students: solver.Family, Euler start on a standard grid, Adam, batch 256.
Objectives: paired (MSE to the teacher endpoint from the same noise), trajectory (mean over k of the MSE to the teacher state at the student's own
sigma_k, cubic Hermite between Heun states), mmd (Gaussian kernels, unbiased estimator) and energy (energy distance) against teacher samples from
independent noise. The restarts of one run are trained side by side; the best is the lowest objective on held-out noise (never on the metrics).

  python ensemble.py --target ring8 --nfe 3 --objective mmd --space base --out DIR
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from solver import SIGMA_0, Family, rho_grid, rollout, start_grid

N_POOL, N_TRAJ, N_TEST, N_VAL = 200_000, 40_000, 20_000, 4096
TARGETS = dict(ring8=dict(w=[1 / 8] * 8, mu=[[4 * math.cos(math.pi * k / 4), 4 * math.sin(math.pi * k / 4)] for k in range(8)], s=[0.3] * 8),
               uneven3=dict(w=[0.6, 0.3, 0.1], mu=[[-2.5, 0.0], [2.5, 1.5], [1.0, -3.0]], s=[0.7, 0.35, 0.2]))
WIDTHS = (0.125, 0.25, 0.5, 1.0)  # kernel widths, times the median distance of the data


class Mixture:
    def __init__(self, name):
        t = TARGETS[name]
        self.w, self.mu, self.s = torch.tensor(t["w"]), torch.tensor(t["mu"]), torch.tensor(t["s"])

    def velocity(self, x, level):
        """(x - D(x, level)) / level; x [..., M, 2], level [...]."""
        s2 = level[..., None, None] ** 2
        v = self.s ** 2 + s2                                             # [..., 1, K]
        r2 = (x ** 2).sum(-1, keepdim=True) - 2 * x @ self.mu.T + (self.mu ** 2).sum(1)
        r = torch.softmax(self.w.log() - v.log() - r2 / (2 * v), -1)     # posterior of each mode
        D = (r * s2 / v) @ self.mu + (r * self.s ** 2 / v).sum(-1, keepdim=True) * x
        return (x - D) / level[..., None, None]

    def sample(self, n, g):
        k = torch.multinomial(self.w, n, replacement=True, generator=g)
        return self.mu[k] + self.s[k][:, None] * torch.randn(n, 2, generator=g)


def teacher(mix, x0, keep=False):
    """Heun, 500 steps; keep: also states and velocities at every level."""
    s, x, xs, vs = rho_grid(500), x0, [], []
    v = mix.velocity(x, s[0])
    for k in range(500):
        if keep:
            xs.append(x), vs.append(v)
        h = s[k + 1] - s[k]
        x = x + h / 2 * (v + mix.velocity(x + h * v, s[k + 1]))
        v = mix.velocity(x, s[k + 1])
    return (x, s, torch.stack(xs + [x]), torch.stack(vs + [v])) if keep else x


def teacher_at(level, idx, s, xs, vs):
    """Teacher states of noises idx [R, M] at levels [R, N]: [N entries of [R, M, 2]], differentiable in level (cubic Hermite)."""
    out = []
    for k in range(level.shape[1]):
        q = level[:, k].clamp(s[-1], s[0])
        i = (torch.searchsorted(-s, -q.detach(), right=True) - 1).clamp(0, len(s) - 2)
        h = (s[i + 1] - s[i])[:, None, None]
        u = (q - s[i])[:, None, None] / h
        x0, x1, v0, v1 = (a[j[:, None], idx] for a, j in ((xs, i), (xs, i + 1), (vs, i), (vs, i + 1)))
        out.append((2 * u ** 3 - 3 * u ** 2 + 1) * x0 + (u ** 3 - 2 * u ** 2 + u) * h * v0 + (3 * u ** 2 - 2 * u ** 3) * x1 + (u ** 3 - u ** 2) * h * v1)
    return out


def distances2(a, b):
    return ((a ** 2).sum(-1)[..., :, None] + (b ** 2).sum(-1)[..., None, :] - 2 * a @ b.transpose(-1, -2)).clamp_min(0)


def discrepancy(x, y, kind, med):
    """Unbiased MMD^2 (sum of Gaussian kernels) or energy distance, per restart: x, y [R, M, 2]."""
    m = x.shape[-2]
    if kind == "energy":
        f = lambda d2: -(d2 + 1e-12).sqrt()  # noqa: E731
        diag = -1e-6
    else:
        f = lambda d2: sum(torch.exp(-d2 / (2 * (w * med) ** 2)) for w in WIDTHS)  # noqa: E731
        diag = len(WIDTHS)
    off = lambda k: (k.sum((-1, -2)) - m * diag) / (m * (m - 1))  # noqa: E731
    dxx = distances2(x, x) * (1 - torch.eye(m))
    dyy = distances2(y, y) * (1 - torch.eye(m))
    return off(f(dxx)) + off(f(dyy)) - 2 * f(distances2(x, y)).mean((-1, -2))


# ---------------------------------------------------------------- metrics
def projected_quantiles(mix, dirs, n):
    """Exact quantiles (i + 1/2) / n of the mixture projected on each direction, by bisection: [A, n]."""
    q, m = (torch.arange(n) + 0.5) / n, dirs @ mix.mu.T
    lo, hi = torch.full((len(dirs), n), -20.0), torch.full((len(dirs), n), 20.0)
    for _ in range(50):
        mid = (lo + hi) / 2
        cdf = sum(w * 0.5 * (1 + torch.erf((mid - m[:, i: i + 1]) / (s * math.sqrt(2)))) for i, (w, s) in enumerate(zip(mix.w, mix.s)))
        lo, hi = torch.where(cdf < q, mid, lo), torch.where(cdf < q, hi, mid)
    return (lo + hi) / 2


def knn_radius(a, k=3):
    return torch.cat([torch.cdist(c, a).kthvalue(k + 1, dim=1)[0] for c in a.split(2000)])


def covered(points, centres, radius):
    """Share of points inside at least one ball (Kynkaanniemi et al.)."""
    return float(torch.cat([(torch.cdist(c, centres) <= radius).any(1) for c in points.split(2000)]).double().mean())


class Metrics:
    def __init__(self, mix, seed=0):
        self.mix, ang = mix, torch.arange(180) * math.pi / 180
        self.dirs = torch.stack([ang.cos(), ang.sin()], 1)
        self.q = projected_quantiles(mix, self.dirs, N_TEST)
        self.data = mix.sample(N_TEST, torch.Generator().manual_seed(900 + seed))
        self.r = knn_radius(self.data)

    def __call__(self, x):
        z = torch.cdist(x, self.mix.mu) / self.mix.s
        near, mode = z.min(1)
        mass = torch.bincount(mode[near <= 3], minlength=len(self.mix.w)) / len(x)
        return dict(sliced_w2=float(((torch.sort(self.dirs @ x.T, 1)[0] - self.q) ** 2).mean().sqrt()),
                    coverage=float((mass >= 0.5 * self.mix.w).double().mean()), between=float((near > 3).double().mean()),
                    precision=covered(x, self.data, self.r), recall=covered(self.data, x, knn_radius(x)),
                    mode_mass=mass.tolist())


def noise(n, seed):
    return SIGMA_0 * torch.randn(n, 2, generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- training
def train(mix, n, objective, space, steps, restarts, lr, batch=256):
    fam, g = Family(n, space), torch.Generator().manual_seed(7)
    th = torch.stack([fam.euler(start_grid(n, r)) for r in range(restarts)]).requires_grad_()
    opt = torch.optim.Adam([th], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 100)
    med = float(torch.cdist(*(mix.sample(2000, g) for _ in range(2))).median())
    if objective == "trajectory":
        x0 = noise(N_TRAJ, 1)
        _, s, xs, vs = teacher(mix, x0, keep=True)
        val = torch.arange(N_TRAJ - N_VAL, N_TRAJ).expand(restarts, -1)
    else:
        x0, val = noise(N_POOL, 1), torch.arange(N_POOL - N_VAL, N_POOL).expand(restarts, -1)
        x1 = teacher(mix, x0)
    n_train = len(x0) - 2 * N_VAL

    def loss(idx, jdx):
        p = fam.unpack(th)
        x = rollout(p, x0[idx], mix.velocity, states=objective == "trajectory")
        if objective == "trajectory":
            return sum(((a - b) ** 2).sum(-1).mean(-1) for a, b in zip(x, teacher_at(p["sigma"][:, 1:], idx, s, xs, vs))) / n
        if objective == "paired":
            return ((x - x1[idx]) ** 2).sum(-1).mean(-1)
        return discrepancy(x, x1[jdx], objective, med)

    hist, bad = [], 0
    for i in range(steps):
        idx, jdx = (torch.randint(n_train, (restarts, batch), generator=g) for _ in range(2))
        l = loss(idx, jdx)
        opt.zero_grad()
        l.sum().backward()
        gn = th.grad.norm(dim=1, keepdim=True)
        if not torch.isfinite(gn).all():
            bad += 1
            th.grad = torch.nan_to_num(th.grad, 0.0, 0.0, 0.0)
        th.grad *= (1.0 / gn.clamp_min(1.0)).nan_to_num(0.0)
        opt.step()
        sched.step()
        if i % 100 == 0 or i == steps - 1:
            with torch.no_grad():
                hist.append(loss(val, val - N_VAL).tolist())
    return fam, th.detach(), hist, dict(median_distance=med, nonfinite_steps=bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True), ap.add_argument("--nfe", type=int), ap.add_argument("--objective"), ap.add_argument("--space", default="base")
    ap.add_argument("--out", required=True), ap.add_argument("--steps", type=int, default=2000), ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-2), ap.add_argument("--reference", action="store_true", help="teacher and data rows only")
    ap.add_argument("--no-metrics", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    t0, mix = time.time(), Mixture(a.target)
    if a.reference:
        rows, best, name, info = [], 0, f"{a.target}_reference", {}
        x = teacher(mix, noise(N_TEST, 50))
        torch.save(x[:4000].float(), out / "samples" / f"{a.target}_teacher.pt")
        torch.save(mix.sample(4000, torch.Generator().manual_seed(77)).float(), out / "samples" / f"{a.target}_data.pt")
        for s in range(3):
            M = Metrics(mix, s)
            rows += [dict(kind="teacher", eval_seed=s, **M(teacher(mix, noise(N_TEST, 50 + s)))),
                     dict(kind="data", eval_seed=s, **M(mix.sample(N_TEST, torch.Generator().manual_seed(800 + s))))]
    else:
        name = f"{a.target}_{a.nfe}steps_{a.objective}_{a.space}"
        fam, th, hist, info = train(mix, a.nfe, a.objective, a.space, a.steps, a.restarts, a.lr)
        best = min(range(a.restarts), key=lambda r: hist[-1][r] if math.isfinite(hist[-1][r]) else math.inf)
        rows, M = [], None if a.no_metrics else Metrics(mix)
        for r in range(a.restarts):
            p = fam.unpack(th[r])
            x = rollout(p, noise(N_TEST, 50), mix.velocity)
            rows.append(dict(kind="student", restart=r, eval_seed=0, best=r == best, objective_value=hist[-1][r],
                             paired_rmse=float(((x - teacher(mix, noise(N_TEST, 50))) ** 2).sum(1).mean().sqrt()) if r == best else None,
                             **({} if M is None else M(x)), sigma=p["sigma"].tolist(), tau0=float(p["tau0"]), c=float(p["c"]), rho=p["rho"].tolist(),
                             eps=p["eps"].tolist(), w=p["w"].tolist()))
            if r == best:
                torch.save(x[:4000].float(), out / "samples" / f"{name}.pt")
        if M is not None:
            for s in (1, 2):
                rows.append(dict(kind="student", restart=best, eval_seed=s, best=True, objective_value=hist[-1][best],
                                 **Metrics(mix, s)(rollout(fam.unpack(th[best]), noise(N_TEST, 50 + s), mix.velocity))))
        info["history"] = hist
    json.dump(dict(target=a.target, nfe=a.nfe, objective=a.objective, space=a.space, lr=a.lr, steps=a.steps, seconds=time.time() - t0, rows=rows, **info),
              open(out / f"o1_{name}.json", "w"))
    print(name, f"{time.time() - t0:.0f}s", {k: v for k, v in rows[best].items() if k not in ("w", "mode_mass")}, flush=True)


if __name__ == "__main__":
    main()
