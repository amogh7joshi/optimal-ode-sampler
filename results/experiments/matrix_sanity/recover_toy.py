"""P2a / P2b: fit our parameterization to a classical solver's outputs on a 2-D Gaussian mixture with the exact denoiser (Directive O's), CPU, float64.

Targets: the official diff-sampler solvers at NFE 4 on 4,096 noises (EDM rho = 7 grid, 80 to 0.002; ab2 / ab3 = ipndm_sampler with max_order 2 / 3).
Fit: paired MSE to those outputs, minimised by Levenberg-Marquardt on all 4,096 noises (deterministic; not our Adam training loop).
Structures (alpha = 1 unless stated; weights in units of the step length):
  solver : only the entries the solver uses are free (a band for Adams), row sums not imposed
  base   : the base sampler's weights: whole lower triangle, row sums tied to the grid
  linear : whole lower triangle, no ties, alpha_1..alpha_{N-1} free (alpha_0 = 1)
Grid: fixed = the solver's; free = log s_1..log s_{N-1} also fitted (s_0 and s_N held; levels stay in [s_N, s_0]).
Restart 0 = the standard start (Euler weights; free grid: rho = 7). Restarts 1-4: Euler weights + 0.1 * normal noise on every free weight; free grid: Directive O's
start_grid(restart). With a fixed grid, restart 0 of the Euler target already is the answer.
  python results/experiments/matrix_sanity/recover_toy.py --out DIR --workers 32
"""
import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "src"), str(ROOT / "toy/ensemble_and_prices")]
import classical  # noqa: E402
from ensemble import Mixture  # noqa: E402  (sets float64)
from provenance import stamp  # noqa: E402
from solver import start_grid  # noqa: E402

N, NOISES, RESTARTS = 4, 4096, 5
STRUCTURES = ("solver", "base", "linear")


def official(solver: str, mix: Mixture, z: torch.Tensor) -> torch.Tensor:
    sys.path.insert(0, str(ROOT / "third_party/diff-sampler/diff-solvers-main"))
    import solver_utils
    import solvers

    solvers.dynamic_thresholding_fn = solver_utils.dynamic_thresholding_fn = lambda x0: x0
    L = torch.tensor(classical.levels(solver, N, "ve"))
    net = lambda x, s, class_labels=None: x - s * mix.velocity(x, s)  # noqa: E731
    net.sigma_min, net.sigma_max = 0.002, 80.0
    name, kw = dict(euler=("euler_sampler", {}), heun=("heun_sampler", {}), dpmpp2m=("dpm_pp_sampler", dict(max_order=2, predict_x0=True, lower_order_final=True))).get(
        solver, ("ipndm_sampler", dict(max_order=classical.ORDER.get(solver))))
    return getattr(solvers, name)(net, z, num_steps=len(L), sigma_min=0.002, sigma_max=80.0, t_steps=L, **kw).reshape(z.shape)  # dpm_pp_sampler adds image dimensions


class Fit:
    """Free vector p <-> (alpha, M, s)."""

    def __init__(self, solver: str, structure: str, free_grid: bool, start: np.ndarray, first_alpha: bool = False):
        self.alpha, self.M, self.s = (torch.tensor(v) for v in classical.matrix(solver, N, "ve"))
        self.structure, self.free_grid, self.start = structure, free_grid, torch.tensor(start)
        mask = classical.support(solver, N, "ve") if structure == "solver" else np.tril(np.ones((N, N)), -1 if structure == "base" else 0) > 0
        self.idx = torch.tensor(np.argwhere(mask))
        h = self.start[1:] - self.start[:-1]
        self.unit = torch.where(h == 0, torch.roll(h, 1), h)  # Heun's corrector is a zero-length step: use its predictor's length
        self.a0 = 0 if first_alpha else 1  # first free alpha
        self.names = [f"w{k + 1}{j + 1}" for k, j in self.idx.tolist()]
        self.names += [f"alpha{k}" for k in range(self.a0, N)] * (structure == "linear") + [f"log_s{k}" for k in range(1, N)] * free_grid

    def pack(self, alpha, M, s) -> torch.Tensor:
        parts = [M[self.idx[:, 0], self.idx[:, 1]] / self.unit[self.idx[:, 0]]]
        parts += [alpha[self.a0:]] * (self.structure == "linear") + [s[1:-1].log()] * self.free_grid
        return torch.cat(parts)

    def unpack(self, p):
        m = len(self.idx)
        s = torch.cat([self.start[:1], p[-(N - 1):].exp(), self.start[-1:]]) if self.free_grid else self.start
        M = torch.zeros(N, N).index_put((self.idx[:, 0], self.idx[:, 1]), p[:m] * self.unit[self.idx[:, 0]])
        if self.structure == "base":
            M = M + torch.diag(s[1:] - s[:-1] - M.sum(1))
        alpha = torch.cat([torch.ones(self.a0), p[m: m + N - self.a0]]) if self.structure == "linear" else torch.ones(N)
        return alpha, M, s

    def rollout(self, p, x, mix):
        alpha, M, s = self.unpack(p)
        vs = []
        for k in range(N):
            vs.append(mix.velocity(x, s[k]))
            x = alpha[k] * x
            for j, v in enumerate(vs):
                x = x + M[k, j] * v
        return x


def lm(residual, p, inside, steps: int = 400):
    """Levenberg-Marquardt on mean(residual^2), at most 0.5 per coordinate and step, steps that leave `inside` are refused; returns (p, loss, iterations)."""
    jac, r, lam = torch.func.jacfwd(residual), residual(p), 1e-3
    loss, small = float(r.square().sum()), 0
    for it in range(steps):
        J = jac(p)
        scale = J.norm(dim=0).clamp_min(1e-12)
        while True:
            A = torch.cat([J / scale, math.sqrt(lam) * torch.eye(len(p))])
            step = torch.linalg.lstsq(A, torch.cat([-r, torch.zeros(len(p))])[:, None], driver="gelsd").solution[:, 0] / scale
            q = p + step * min(1.0, 0.5 / float(step.abs().max().clamp_min(1e-300)))
            rq = residual(q)
            new = float(rq.square().sum()) if inside(q) else math.inf
            if math.isfinite(new) and new < loss:
                break
            lam *= 4
            if lam > 1e12:
                return p, loss, it
        small = small + 1 if loss - new < 1e-10 * loss else 0
        p, r, loss, lam = q, rq, new, max(lam / 5, 1e-15)
        if loss < 1e-30 or small >= 5:
            return p, loss, it + 1
    return p, loss, steps


def cell(task):
    torch.set_num_threads(1)
    target, solver, structure, free_grid, restarts = task
    mix, t0 = Mixture(target), time.time()
    z = torch.randn(NOISES, 2, generator=torch.Generator().manual_seed(0))
    y = official(solver, mix, z)
    x0, var = classical.levels(solver, N, "ve")[0] * z, float((y - y.mean(0)).square().mean())
    true_grid = classical.matrix(solver, N, "ve")[2]
    exact = Fit(solver, structure, free_grid, true_grid)
    truth = exact.pack(exact.alpha, exact.M, exact.s)
    runs = []
    for restart in range(restarts):
        start = start_grid(N, restart).numpy() if free_grid else true_grid
        fit = Fit(solver, structure, free_grid, start)
        s = torch.tensor(start)
        p = fit.pack(torch.ones(N), torch.diag(s[1:] - s[:-1]), s)
        if restart:
            g = torch.Generator().manual_seed(restart)
            p[: len(fit.idx)] += 0.1 * torch.randn(len(fit.idx), generator=g)
        residual = lambda q: ((fit.rollout(q, x0, mix) - y) / math.sqrt(y.numel())).flatten()  # noqa: E731
        first = float(residual(p).square().sum())
        p, loss, its = lm(residual, p, lambda q: not free_grid or bool(((q[-(N - 1):] >= math.log(0.002) - 1e-9) & (q[-(N - 1):] <= math.log(80.0) + 1e-9)).all()))
        alpha, M, s = fit.unpack(p)
        err = exact.pack(alpha, M, s) - truth
        runs.append(dict(restart=restart, loss_start=first, loss=loss, relative_loss=loss / var, iterations=its, M=M.tolist(), alpha=alpha.tolist(), s=s.tolist(),
                         err_w=float(((M - exact.M) / exact.unit[:, None]).abs().max()), err_M=float((M - exact.M).abs().max()), err_alpha=float((alpha - 1).abs().max()),
                         err_log_s=float((s / exact.s).log().abs().max()), params=(err + truth).tolist()))
    J = torch.func.jacfwd(lambda q: (exact.rollout(q, x0, mix) / math.sqrt(y.numel() * var)).flatten())(truth)
    _, S, V = torch.linalg.svd(J, full_matrices=False)
    A, M, sg = classical.matrix(solver, N, "ve")
    same = classical.rollout(lambda x, l: mix.velocity(x, torch.tensor(float(l))), x0, A, M, sg)
    return dict(target=target, solver=solver, structure=structure, grid="free" if free_grid else "fixed", output_variance=var, names=exact.names, truth=truth.tolist(), runs=runs,
                singular_values=S.tolist(), weakest=V[-1].tolist(), reproduction_max=float((same - y).abs().max()), output_max=float(y.abs().max()), seconds=round(time.time() - t0))


def ranks() -> list[dict]:
    """Independent directions of the full linear rule with alpha_0 .. alpha_{N-1}: singular values of the output Jacobian (relative to the output sd)."""
    out = []
    for target in ("uneven3", "ring8"):
        mix, z = Mixture(target), torch.randn(NOISES, 2, generator=torch.Generator().manual_seed(0))
        for solver in ("euler", "dpmpp2m"):
            f = Fit(solver, "linear", True, classical.matrix(solver, N, "ve")[2], first_alpha=True)
            p = f.pack(f.alpha, f.M, f.s)
            y = f.rollout(p, 80 * z, mix)
            J = torch.func.jacfwd(lambda q: (f.rollout(q, 80 * z, mix) / (y.std() * math.sqrt(y.numel()))).flatten())(p)
            keep = [i for i, n in enumerate(f.names) if n != "alpha0"]
            S, S1 = torch.linalg.svdvals(J), torch.linalg.svdvals(J[:, keep])
            alone = J[:, [f.names.index("alpha0")]]
            left = alone - J[:, keep] @ torch.linalg.lstsq(J[:, keep], alone, driver="gelsd").solution
            out.append(dict(target=target, at=solver, parameters=len(p), singular_values=S.tolist(), smallest=float(S[-1]), smallest_without_alpha0=float(S1[-1]),
                            alpha0_effect=float(alone.norm()), alpha0_effect_not_explained_by_the_rest=float(left.norm())))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--targets", nargs="+", default=["uneven3", "ring8"])
    ap.add_argument("--solvers", nargs="+", default=list(classical.SOLVERS))
    ap.add_argument("--structures", nargs="+", default=list(STRUCTURES))
    ap.add_argument("--restarts", type=int, default=RESTARTS)
    ap.add_argument("--name", default="recovery_toy")
    a = ap.parse_args()
    torch.set_num_threads(1)
    tasks = [(t, s, c, g, a.restarts) for t in a.targets for s in a.solvers for c in a.structures for g in (False, True)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        cells = []
        for c in pool.imap_unordered(cell, tasks):
            cells.append(c)
            print(c["target"], c["solver"], c["structure"], c["grid"], f"repro {c['reproduction_max']:.1e} sv {c['singular_values'][0]:.2g}..{c['singular_values'][-1]:.2g}",
                  " | ".join(f"{r['relative_loss']:.1e} w {r['err_w']:.1e} s {r['err_log_s']:.1e} ({r['iterations']})" for r in c["runs"]), f"{c['seconds']}s", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"{a.name}.json").write_text(json.dumps(stamp(dict(cells=cells, ranks=ranks(), noises=NOISES, nfe=N, restarts=a.restarts)), indent=1))
