"""P2c: fit the matrix to Euler's and Adams-Bashforth 3's outputs on SiT-XL/2 (NFE 4, guidance 1.375, 1,024 noises, uniform grid fixed, alpha = 1).

Free: the entries the solver uses (Euler 4, Adams-Bashforth 3: 9), row sums not imposed. Start: Euler weights times (1 + 0.3 normal) on the diagonal (Euler's own
weights would already be the Euler answer; the same start is used for both). Paired MSE to the outputs of the main table's reference code, all noises in every step,
minimised by Levenberg-Marquardt with the exact Jacobian (forward-mode derivatives); fp32, TF32 off.
  python results/experiments/matrix_sanity/recover_sit.py --solver ab3 --out DIR
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.autograd.forward_ad as fwAD
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[3] / "src")]
import backbones  # noqa: E402
import classical  # noqa: E402
import reproduce  # noqa: E402
from provenance import stamp  # noqa: E402

N = 4


@torch.no_grad()
def main(solver: str, out: str, count: int, batch: int, iterations: int) -> None:
    out, t0 = Path(out).resolve(), time.time()
    backbone = backbones.load("sit", fast=False)
    reference = reproduce.sit_reference(backbone)
    reproduce.precision(backbone, strict=True)  # after the import above, which turns TF32 on
    chunks = [backbone.eval_inputs(i) for i in torch.arange(count).split(batch)]
    y = [reference(solver, N, z, c) for z, c in chunks]
    n = count * y[0][0].numel()
    _, M0, s = classical.matrix(solver, N, "flow")
    idx, h = np.argwhere(classical.support(solver, N, "flow")), 1 / N
    truth = np.array([M0[k, j] for k, j in idx]) / h
    v = lambda x, k, c: backbone.velocity(x, torch.tensor(float(s[k]), device=x.device), c)  # noqa: E731

    def finish(x, vs, M, c, k):
        """x_N from the state x_k and v_0..v_{k-1}."""
        vs = list(vs)
        for i in range(k, N):
            vs.append(v(x, i, c))
            x = x + sum(float(M[i, j]) * w for j, w in enumerate(vs) if M[i, j] != 0)
        return x

    def matrix(p):
        M = np.zeros((N, N))
        M[idx[:, 0], idx[:, 1]] = p * h
        return M

    def loss_of(p):
        M = matrix(p)
        return sum(float((finish(z, [], M, c, 0) - r).double().square().sum()) for (z, c), r in zip(chunks, y)) / n

    def normal_equations(p):
        M, A, b = matrix(p), np.zeros((len(p), len(p))), np.zeros(len(p))
        for (z, c), r in zip(chunks, y):
            xs, vs = [z], []
            for i in range(N):
                vs.append(v(xs[-1], i, c))
                xs.append(xs[-1] + sum(float(M[i, j]) * w for j, w in enumerate(vs) if M[i, j] != 0))
            cols = []
            for k, j in idx:  # entry (k, j) moves x_{k+1} along v_j; carry that tangent through the later calls
                dx, dvs = h * vs[j], {}
                for i in range(k + 1, N):
                    with fwAD.dual_level(), sdpa_kernel(SDPBackend.MATH):
                        dvs[i] = fwAD.unpack_dual(v(fwAD.make_dual(xs[i], dx), i, c)).tangent
                    dx = dx + sum(float(M[i, m]) * w for m, w in dvs.items() if M[i, m] != 0)
                cols.append(dx.flatten())
            J, res = torch.stack(cols).double(), (xs[-1] - r).double().flatten()
            A += (J @ J.T).cpu().numpy() / n
            b += (J @ res).cpu().numpy() / n
        return A, b

    p = np.zeros(len(truth))
    diag = idx[:, 0] == idx[:, 1]
    p[diag] = 1 + 0.3 * np.random.default_rng(0).standard_normal(N)
    start, loss, lam, history = p.copy(), loss_of(p), 1e-4, []
    var = float(torch.cat(y).double().var())
    for it in range(iterations):
        A, b = normal_equations(p)
        history.append(dict(iteration=it, loss=loss, relative_loss=loss / var, max_error=float(np.abs(p - truth).max()), damping=lam, seconds=round(time.time() - t0)))
        print(json.dumps(history[-1]), flush=True)
        accepted = False
        while lam < 1e6 and not accepted:
            q = p - np.linalg.solve(A + lam * np.diag(np.diag(A)), b)
            new = loss_of(q)
            accepted = new < loss
            lam = max(lam / 10, 1e-12) if accepted else max(lam, 1e-8) * 10
        if not accepted:
            break
        gain, p, loss = 1 - new / loss, q, new
        if gain < 1e-2:
            break
    A, _ = normal_equations(p)
    sv = np.sqrt(np.linalg.eigvalsh(A)[::-1] / var)
    result = dict(model="sit", solver=solver, nfe=N, count=count, guidance=backbone.guidance, entries=[[int(k) + 1, int(j) + 1] for k, j in idx], true=(truth * h).tolist(), start=(start * h).tolist(),
                  recovered=(p * h).tolist(), max_error_M=float(np.abs(p - truth).max() * h), max_error_w=float(np.abs(p - truth).max()), loss=loss, relative_loss=loss / var, loss_start=history[0]["loss"],
                  loss_at_truth=loss_of(truth), output_variance=var, singular_values=sv.tolist(), history=history, gpu=torch.cuda.get_device_name(), seconds=round(time.time() - t0))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"recovery_sit_{solver}.json").write_text(json.dumps(stamp(result), indent=1))
    print(json.dumps({k: result[k] for k in ("solver", "max_error_M", "relative_loss", "loss_at_truth", "seconds")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solver", choices=("euler", "ab3"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--iterations", type=int, default=15)
    main(**vars(ap.parse_args()))
