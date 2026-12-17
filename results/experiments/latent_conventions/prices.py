"""Directive B STEP 2: first-order prices of the conventions of the S2 tableau at trained S2 controls (no training).

Point: an S2 control (results/experiments/endpoint/controls/<model>_N<n>_s<seed>_A1.json free endpoint, _A2 fixed endpoint),
written as src/relaxations.RelaxedTableau with every convention's coordinates present and at zero (lam = 1): the same sampler.
Costs on the first n = 1000 test noises (teacher sample ref of the same noise and class), fp32 nets with TF32 off, fp64 sums:
  mmd         : the training cost, backbone.cost() features (DINOv2) and cubic kernel, against the teacher bank (bank.pt);
  mse         : paired latent MSE, mean over samples and elements of (x - ref)^2;
  feat_paired : paired DINOv2 features, mean over samples of |phi(x) - phi(ref)|^2 (the training feature network).
g = dJ/dtheta over all coordinates in one backward pass per cost (MMD: costate dJ/dfeatures of all n samples first, then
per-chunk backward of features . costate). Four quarters of the n noises give four estimates g_q (= 4 x the quarter's part),
their mean is g; SE over quarters = sd / 2.
Trust region: steps whose RMS change of the final samples (model units) is delta = 0.01 rms(ref). G = Gauss-Newton metric of
a convention's freed coordinates, G_ij = mean over samples and elements of (dx/dtheta_i)(dx/dtheta_j), by central differences
(step h = 1e-3) on the first 64 test noises. Predicted first-order decrease of J for the best step in that region:
  price = delta sqrt(g^T G^+ g)  (G^+ pseudo-inverse, eigenvalues below 1e-10 max dropped); also price / J and ||g|| (raw).
Per convention (src/relaxations.coordinates): endpoint, levels, consistency, x0_scale, history, afs; plus 'own' = S2's own
coordinates (log a_1..a_N, B below the sub-diagonal), whose gradient is the stationarity check of the trained point.
python prices.py --model sit --control C.json --out P.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import backbones  # noqa: E402
import endpoint  # noqa: E402
import relaxations  # noqa: E402
import shooting  # noqa: E402
from provenance import stamp  # noqa: E402

N_TEST, N_FD, H, QUARTERS, TRUST = 1000, 64, 1e-3, 4, 0.01
COSTS = ("mmd", "mse", "feat_paired")


def flat_index(point):
    """name -> (offset, size) of each parameter in the flat gradient vector."""
    out, off = {}, 0
    for k, p in point.params.items():
        out[k] = (off, p.numel())
        off += p.numel()
    return out, off


def gradients(point, backbone, data, cost, bank, kind, chunk):
    noise, label, ref = data["noise"], data["label"], data["ref"]
    n, params = len(noise), list(point.params.values())
    _, size = flat_index(point)
    lab = lambda i: None if label is None else label[i:i + chunk]  # noqa: E731
    with torch.no_grad():
        xs = torch.cat([point.generate(backbone, noise[i:i + chunk], lab(i)) for i in range(0, n, chunk)])
    if kind == "mmd":
        F = cost.features(backbone, xs).double().requires_grad_()
        J = cost.mmd(F, bank)
        costate = torch.autograd.grad(J, F)[0]
        J = float(J)
    elif kind == "mse":
        J = float((xs.double() - ref.double()).square().mean())
    else:
        R = cost.features(backbone, ref).double()
        J = float((cost.features(backbone, xs).double() - R).square().sum(1).mean())
    parts = torch.zeros(QUARTERS, size, dtype=torch.float64, device=backbone.device)
    for i in range(0, n, chunk):
        x = point.generate(backbone, noise[i:i + chunk], lab(i), grad=True)
        if kind == "mmd":
            tot = (cost.features(backbone, x, grad=True).double() * costate[i:i + chunk]).sum()
        elif kind == "mse":
            tot = (x.double() - ref[i:i + chunk].double()).flatten(1).square().mean(1).sum() / n
        else:
            tot = (cost.features(backbone, x, grad=True).double() - R[i:i + chunk]).square().sum(1).sum() / n
        gs = torch.autograd.grad(tot, params, allow_unused=True)
        parts[i * QUARTERS // n] += torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1).double() for g, p in zip(gs, params)])
    return J, parts * QUARTERS  # [QUARTERS, size]: estimates of g


@torch.no_grad()
def jacobian_columns(point, backbone, data, coords, index):
    """dx/dtheta for each (param, flat) in coords: [n_fd * d, len(coords)] by central differences."""
    z, y = data["noise"][:N_FD], None if data["label"] is None else data["label"][:N_FD]
    cols = []
    for name, flat, _ in coords:
        p = point.params[name]
        keep = p.detach().clone()
        out = []
        for sgn in (1, -1):
            p.view(-1)[flat] += sgn * H
            out.append(point.generate(backbone, z, y).double().reshape(-1))
            p.copy_(keep)
        cols.append((out[0] - out[1]) / (2 * H))
    return torch.stack(cols, 1)


def price(g: torch.Tensor, G: torch.Tensor, delta: float) -> float:
    w, V = torch.linalg.eigh(G)
    keep = w > 1e-10 * w.max()
    proj = V[:, keep].T @ g
    return float(delta * torch.sqrt((proj.square() / w[keep]).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=N_TEST)
    ap.add_argument("--chunk", type=int)
    ap.add_argument("--feature-chunk", type=int, help="decode / feature batch (default the backbone's; 4 fits a 24 GB L4 for SiT)")
    args = ap.parse_args()
    start = time.time()
    backbone = backbones.load(args.model)
    endpoint.strict(backbone)
    dev, chunk = backbone.device, args.chunk or backbone.train_batch
    if args.feature_chunk:
        backbone.feature_chunk = args.feature_chunk
    saved = json.loads(Path(args.control).read_text())
    a, B, s = endpoint.control_tableau(saved, dev)
    point = relaxations.RelaxedTableau(a.cpu().numpy(), B.cpu().numpy(), (), torch.float64, dev, afs_blend=True)
    data = {k: (v[:args.n] if v is not None else None) for k, v in backbone.split("test").items()}
    with torch.no_grad():  # the relaxed point at zero is the S2 sampler
        same = float((point.generate(backbone, data["noise"][:8], None if data["label"] is None else data["label"][:8]).double()
                      - shooting.generate(backbone, a.float(), B.float(), data["noise"][:8], None if data["label"] is None else data["label"][:8]).double()).abs().max())
    conv = relaxations.coordinates(point)
    index, _ = flat_index(point)
    own = [("log_a", k, f"log a_{k + 1}") for k in range(point.n)]
    own += [("free_B", k * point.n + j, f"B[{k},{j}]") for k in range(point.n + 1) for j in range(point.n) if j <= k - 2 and j > k - 4]
    conv = dict(conv, own=own)
    all_coords = [c for v in conv.values() for c in v]
    X = jacobian_columns(point, backbone, data, all_coords, index)
    col = {(c[0], c[1]): i for i, c in enumerate(all_coords)}
    delta = TRUST * float(data["ref"].double().square().mean().sqrt())
    cost = backbone.cost()
    bank = torch.load(backbone.data / "bank.pt").to(dev).double()
    result = dict(model=args.model, control=args.control, n=args.n, n_fd=N_FD, fd_step=H, trust_delta=delta, same_as_s2_max_abs=same,
                  a=a.tolist(), B=B.tolist(), costs={})
    for kind in COSTS:
        J, gq = gradients(point, backbone, data, cost, bank, kind, chunk)
        g = gq.mean(0)
        rows = {}
        for name, cs in conv.items():
            if not cs:
                continue
            idx = torch.tensor([index[p][0] + f for p, f, _ in cs], device=dev)
            Xc = X[:, [col[(p, f)] for p, f, _ in cs]]
            G = Xc.T @ Xc / Xc.shape[0]
            per_q = [price(q[idx], G, delta) for q in gq]
            p_all = price(g[idx], G, delta)
            rows[name] = dict(coordinates=[c[2] for c in cs], gradient=g[idx].tolist(), gradient_se=(gq[:, idx].std(0) / QUARTERS ** 0.5).tolist(),
                              norm=float(g[idx].norm()), price=p_all, price_rel=p_all / abs(J), price_quarters=per_q,
                              price_se=float(np.std(per_q, ddof=1) / QUARTERS ** 0.5), rms_per_coordinate=(G.diagonal().sqrt()).tolist())
        result["costs"][kind] = dict(J=J, conventions=rows)
        print(kind, f"J {J:.4g}", {k: round(v["price_rel"], 5) for k, v in rows.items()}, flush=True)
    result.update(seconds=round(time.time() - start), definitions=__doc__, plain_name="first-order convention prices at a trained S2 sampler",
                  registry_row="none")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(stamp(result), indent=1))


if __name__ == "__main__":
    main()
