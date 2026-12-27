"""Directive O3 runs: d = 64 Gaussian data, start N(0, sigma_0^2 I), costs against the teacher or against the data.

Teacher: the exact probability flow from sigma_0 to SIGMA_MIN (the limit of the 500-step Heun teacher): x_0 - mu is multiplied by
T(lam) = sqrt((lam + SIGMA_MIN^2) / (lam + sigma_0^2)). Costs: paired (MSE to the teacher endpoint from the same noise), w2 (squared), mmd (kernel of O2).
  python gauss_predictions.py run --out DIR --workers 64
"""
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import torch

from prices import Problem, minimise
from solver import SIGMA_0, SIGMA_MIN, start_grid

RELAX = ("endpoint", "placement", "analytic_first", "first_sum", "all_sums", "full_linear")


class Target(Problem):
    """prior slot = target: 'teacher' or 'data'."""

    def __init__(self, d, cost, n, space, target):
        super().__init__(d, cost, n, space, "edm")
        self.target = target
        if target == "teacher":
            T = ((self.lam + SIGMA_MIN ** 2) / (self.lam + SIGMA_0 ** 2)).sqrt()
            self.shift, self.var = -self.mu * T, (SIGMA_0 * T) ** 2


def tasks(restarts):
    out = []
    for n in (9, 8, 7, 6, 5, 4, 3, 2):
        for target in ("data", "teacher"):
            for s in ("base",) if n == 9 else ("base", *RELAX, "placement_analytic"):
                out += [(target, "w2", n, s, r) for r in range(restarts)]
        if n in (2, 3, 4, 6):
            out += [("teacher", c, n, s, r) for c in ("mmd", "paired") for s in ("base", "endpoint") for r in range(restarts)]
    return out


def run_one(t):
    torch.set_num_threads(1)
    target, cost, n, space, restart = t
    t0, P = time.time(), Target(64, cost, n, space, target)
    th, info = minimise(P, P.fam.euler(start_grid(n, restart)))
    return dict(target=target, cost_name=cost, nfe=n, space=space, restart=restart, seconds=time.time() - t0, theta=th.tolist(), **info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "analyse"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--restarts", type=int, default=20)
    ap.add_argument("--nfe", type=int, nargs="*")
    a = ap.parse_args()
    if a.mode == "analyse":
        import gauss_predictions_analysis
        gauss_predictions_analysis.main(Path(a.out))
    else:
        T = [t for t in tasks(a.restarts) if not a.nfe or t[2] in a.nfe]
        with mp.get_context("spawn").Pool(a.workers) as pool, open(Path(a.out) / "o3_runs.jsonl", "w") as f:
            for i, r in enumerate(pool.imap_unordered(run_one, T, chunksize=1)):
                f.write(json.dumps(r) + "\n")
                f.flush()
        print("DONE", len(T), flush=True)
