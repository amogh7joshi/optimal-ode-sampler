"""Directive G STEP 1: first-order price of relaxing the guidance combination at a trained S2 optimum (no training).

Point: a free-endpoint S2 control as src/relaxed_guidance.RelaxedGuidance at E = 0 (the same sampler), coordinates
theta = (own: log a_1..a_N, free_B below the sub-diagonal; E: entries j < k), float64 coefficients, fp32 nets, TF32 off
(endpoint.strict). J = the training cost (backbone.cost(): DINOv2 [CLS; mean patch], cubic-kernel MMD, fp64 kernel sums)
of the first n test noises (teacher data of the backbone, disjoint from calib and val) against the teacher bank.
Per-sample gradients (src/analysis.py convention): costate lam = dJ/dfeatures over all n samples, g_i = n J_i^T lam_i, each
sample on its own copies of the velocity-form coefficients (alpha, W, F, t), chained to theta through the exact Jacobian of
relaxed_velocity; mean_i g_i = dJ/dtheta. MMD is batch coupled, so the floors below are approximate (as C1).
Metric: G = Gauss-Newton metric of the final samples, G_ab = mean over samples and elements of (dx/dtheta_a)(dx/dtheta_b), by
central differences (step 1e-3) on the first 64 test noises.
Projection off the CFG-consistent directions (S2's own coordinates), in the metric G (Schur complement):
  g_E' = g_E - G_Eo G_oo^+ g_o (per sample),   G_E' = G_EE - G_Eo G_oo^+ G_oE.
g_E' is the part of the gradient the current sampler cannot use, with the own coordinates free to re-optimise along.
Reported, each with its sampling floor (C1: floor = sqrt(sum_coord var_i / n), the norm of a pure-noise mean gradient):
- total: ||g_E'||; per step j (evaluation j): ||g_E'|| over the column E[:, j];
- per-step guidance scale s_j (direction E[:, j] = B[:, j], i.e. d s_j = 1): dJ/ds_j = d_j . g_E' with its SE (sd_i / sqrt n);
  dJ/ds_j < 0 = step j wants more guidance; also the global scale s (all steps together, sum_j d_j);
- predicted first-order decrease of J for the best step of RMS size delta = 0.01 rms(ref) in the final samples:
  price = delta sqrt(g'^T G'^+ g') (pseudo-inverse, eigenvalues below 1e-10 max dropped), with its noise floor
  delta sqrt(tr(G'^+ Cov(g'_i)) / n); for the whole relaxation, per step column, the per-step scale subspace (N directions)
  and the global scale; price / J; and the trust-region optimal per-step scale change ds (in the scale subspace).
- own: ||g_own|| and its floor (stationarity of the S2 point).
python price.py --model sit --control S2.json --out P.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import backbones  # noqa: E402
import endpoint  # noqa: E402
import relaxed_guidance as rg  # noqa: E402
from provenance import stamp  # noqa: E402

N_TEST, N_FD, H, TRUST = 1000, 64, 1e-3, 0.01


def coefficient_jacobian(point, coords) -> torch.Tensor:
    """d(alpha, W, F, t flattened) / d theta [C, P], float64."""
    c = torch.cat([v.reshape(-1) for v in point.velocity()])
    rows = []
    for i in range(len(c)):
        gs = torch.autograd.grad(c[i], [point.params[k] for k in ("log_a", "free_B", "E")], retain_graph=True, allow_unused=True)
        g = dict(zip(("log_a", "free_B", "E"), gs))
        rows.append(torch.stack([g[p].reshape(-1)[f] if g[p] is not None else c.new_zeros(()) for p, f, _, _ in coords]))
    return torch.stack(rows).detach()


def per_sample(point, backbone, data, cost, bank, chunk):
    """J and the per-sample gradients wrt the coefficient copies [n, C], float64."""
    noise, label = data["noise"], data["label"]
    n = len(noise)
    lab = lambda i: None if label is None else label[i:i + chunk]  # noqa: E731
    coeffs = [v.detach() for v in point.velocity()]
    with torch.no_grad():
        xs = torch.cat([rg.generate_from(backbone, *coeffs, noise[i:i + chunk], lab(i)) for i in range(0, n, chunk)])
    F = cost.features(backbone, xs).double().requires_grad_()
    J = cost.mmd(F, bank)
    lam = torch.autograd.grad(J, F)[0]
    out = []
    for i in range(0, n, chunk):
        z = noise[i:i + chunk]
        copies = [v.expand(len(z), *v.shape).clone().requires_grad_() for v in coeffs]
        x = rg.generate_from(backbone, *copies, z, lab(i), grad=True)
        tot = (cost.features(backbone, x, grad=True).double() * lam[i:i + chunk]).sum() * n
        gs = torch.autograd.grad(tot, copies)
        out.append(torch.cat([g.reshape(len(z), -1) for g in gs], 1).detach().double())
    return float(J), torch.cat(out), xs


@torch.no_grad()
def fd_jacobian(point, backbone, data, coords) -> torch.Tensor:
    """dx/dtheta on the first N_FD test noises [N_FD * d, P], central differences."""
    z, y = data["noise"][:N_FD], None if data["label"] is None else data["label"][:N_FD]
    cols = []
    for name, flat, _, _ in coords:
        p = point.params[name]
        keep = p.detach().clone()
        out = []
        for sgn in (1, -1):
            p.view(-1)[flat] += sgn * H
            out.append(torch.cat([point.generate(backbone, z[i:i + 32], None if y is None else y[i:i + 32]) for i in range(0, N_FD, 32)]).double().reshape(-1))
            p.copy_(keep)
        cols.append((out[0] - out[1]) / (2 * H))
    return torch.stack(cols, 1)


def pinv(G: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(G)
    keep = w > 1e-10 * w.max()
    return (V[:, keep] / w[keep]) @ V[:, keep].T


def norm_floor(g: np.ndarray) -> dict:
    """||mean g_i|| and its sampling floor sqrt(sum_coord var / n) (C1), g [n, P]."""
    m = g.mean(0)
    floor = math.sqrt(float(g.var(0, ddof=1).sum()) / len(g))
    return dict(norm=float(np.linalg.norm(m)), floor=floor, ratio=float(np.linalg.norm(m)) / floor)


def price(g: np.ndarray, G: np.ndarray, delta: float, J: float) -> dict:
    """Best first-order decrease for an RMS-delta step in metric G, and its noise floor; g [n, P]."""
    m, Gi = g.mean(0), pinv(G)
    cov = np.atleast_2d(np.cov(g, rowvar=False))
    p = delta * math.sqrt(max(float(m @ Gi @ m), 0.0))
    f = delta * math.sqrt(max(float(np.trace(Gi @ cov)) / len(g), 0.0))
    return dict(price=p, price_rel=p / abs(J), floor=f, floor_rel=f / abs(J), ratio=p / f if f > 0 else None, step=(-delta * Gi @ m / max(math.sqrt(float(m @ Gi @ m)), 1e-300)).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=N_TEST)
    ap.add_argument("--chunk", type=int)
    args = ap.parse_args()
    start = time.time()
    backbone = backbones.load(args.model)
    endpoint.strict(backbone)
    dev, chunk = backbone.device, args.chunk or backbone.train_batch
    saved = json.loads(Path(args.control).read_text())
    point = rg.restore(saved, torch.float64, dev)
    coords = rg.coordinates(point)
    own = np.array([c[3] == "own" for c in coords])
    data = {k: (v[:args.n] if v is not None else None) for k, v in backbone.split("test").items()}
    cost, bank = backbone.cost(), torch.load(backbone.data / "bank.pt").to(dev).double()
    Jc = coefficient_jacobian(point, coords)
    J, gc, xs = per_sample(point, backbone, data, cost, bank, chunk)
    g = (gc @ Jc).cpu().numpy()  # [n, P] per-sample gradients in theta
    X = fd_jacobian(point, backbone, data, coords)
    G = (X.T @ X / X.shape[0]).cpu().numpy()
    delta = TRUST * float(data["ref"].double().square().mean().sqrt())
    a, B, E = (v.detach().cpu().numpy() for v in point.tableau())
    n = point.n
    # Schur projection off the own (CFG-consistent) coordinates
    Goo, GoE, GEE = G[np.ix_(own, own)], G[np.ix_(own, ~own)], G[np.ix_(~own, ~own)]
    A = GoE.T @ pinv(Goo)
    gE = g[:, ~own] - g[:, own] @ A.T
    GEp = GEE - A @ GoE
    Ecoords = [c for c in coords if c[3] == "E"]
    col = lambda j: np.array([int(c[2][2:-1].split(",")[1]) == j for c in Ecoords])  # noqa: E731
    D = np.zeros((len(Ecoords), n))  # per-step scale directions: E[k, j] = B[k, j]
    for r, c in enumerate(Ecoords):
        k, j = (int(v) for v in c[2][2:-1].split(","))
        D[r, j] = B[k, j]
    gs, GD = gE @ D, D.T @ GEp @ D  # per-sample dJ/ds_j, metric of the scale subspace
    glob, Gg = gE @ D.sum(1, keepdims=True), D.sum(1, keepdims=True).T @ GEp @ D.sum(1, keepdims=True)
    steps = []
    for j in range(n):
        m = col(j)
        se = float(gs[:, j].std(ddof=1) / math.sqrt(len(gs)))
        dj = float(gs[:, j].mean())
        steps.append(dict(step=j, coordinates=[c[2] for c, k in zip(Ecoords, m) if k], gradient=gE[:, m].mean(0).tolist(), **norm_floor(gE[:, m]),
                          dJ_ds=dj, dJ_ds_se=se, z=dj / se, wants="more guidance" if dj < -2 * se else "less guidance" if dj > 2 * se else "unresolved (within 2 SE)",
                          price=price(gE[:, m], GEp[np.ix_(m, m)], delta, J)))
    pscale = price(gs, GD, delta, J)
    result = dict(model=args.model, control=args.control, nfe=n, seed=saved.get("seed"), guidance=point.guidance, n=args.n, n_fd=N_FD, fd_step=H,
                  trust_delta=delta, trust_rel=TRUST, J=J, method_version=rg.METHOD_VERSION, init_method_version=rg.S2_METHOD_VERSION,
                  coordinates=[c[2] for c in coords], blocks=[c[3] for c in coords],
                  own=dict(gradient=g[:, own].mean(0).tolist(), **norm_floor(g[:, own]), price=price(g[:, own], Goo, delta, J)),
                  relaxation_raw=dict(**norm_floor(g[:, ~own])),
                  relaxation=dict(gradient=gE.mean(0).tolist(), **norm_floor(gE), price=price(gE, GEp, delta, J)),
                  per_step=steps,
                  per_step_scale=dict(dJ_ds=gs.mean(0).tolist(), dJ_ds_se=(gs.std(0, ddof=1) / math.sqrt(len(gs))).tolist(), price=pscale,
                                      trust_step_ds=pscale["step"]),
                  global_scale=dict(dJ_ds=float(glob.mean()), dJ_ds_se=float(glob.std(ddof=1) / math.sqrt(len(glob))), price=price(glob, Gg, delta, J)),
                  a=a.tolist(), B=B.tolist(), metric_eigs_relaxation=np.linalg.eigvalsh(GEp).tolist(),
                  seconds=round(time.time() - start), plain_name="first-order price of the relaxed guidance combination at a trained S2 sampler",
                  registry_row="none", definitions=__doc__)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(stamp(result), indent=1))
    r = result["relaxation"]
    print(f"J {J:.4g} own |g| {result['own']['norm']:.3g} (floor {result['own']['floor']:.3g}) relax |g'| {r['norm']:.3g} (floor {r['floor']:.3g}) "
          f"price/J {r['price']['price_rel']:.4g} (floor {r['price']['floor_rel']:.4g}) dJ/ds_j {[round(s['z'], 2) for s in steps]} z", flush=True)


if __name__ == "__main__":
    main()
