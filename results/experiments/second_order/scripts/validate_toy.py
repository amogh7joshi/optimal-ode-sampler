"""fp64 validation of src/hessian.py on a 2-D toy (CPU): forward-over-reverse Hessian, double backward and central differences
of exact gradients against the dense autograd Hessian, in p and in own coordinates (S2, A3 tableau, A1 softmax), at the
learned S2 optimum and at a perturbed (non-stationary) point where the chain rule's second-order term matters.
Run from the repo root: python results/experiments/second_order/scripts/validate_toy.py [--model toy_moons_flow] [--out J.json]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
import backbones  # noqa: E402
import hessian as hs  # noqa: E402


def fp64_toy(name):
    bb = backbones.load(name)
    bb.net = bb.net.double()

    def denoise(u, sigma, y):
        s = torch.as_tensor(sigma, dtype=torch.float64, device=u.device)
        if bb.kind == "flow":
            t = 1 / (1 + s)
            xt = t * u
            return xt + (1 - t) * bb.net(xt, t.reshape(-1).expand(u.shape[0]))
        cs, co, ci = 1 / (s ** 2 + 1), s / (s ** 2 + 1).sqrt(), 1 / (s ** 2 + 1).sqrt()
        return cs * u + co * bb.net(ci * u, (s.log() / 4).reshape(-1).expand(u.shape[0]))

    bb.denoise = denoise
    return bb


def dense_J(ob):
    def J(p):
        f = torch.cat([ob.phi(ob.rollout(p, sl)) for sl in ob.slices]).double()
        return ob.mmd(f)
    return J


def rel(a, b):
    return float((a - b).norm() / b.norm())


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--model", default="toy_moons_flow")
    pa.add_argument("--n", type=int, default=256)
    pa.add_argument("--out", default="results/experiments/second_order/out/validate_toy.json")
    a = pa.parse_args()
    torch.manual_seed(0)
    bb = fp64_toy(a.model)
    ctl = json.loads((ROOT / "results/experiments/toy2d_src" / a.model / "N4_s123.json").read_text())
    A, B = np.array(ctl["a"]), np.array(ctl["B"])
    n = B.shape[1]
    ob = hs.Objective(bb, n, A[0], cost="points", n=a.n)
    ob.z, ob.dtype = ob.z.double(), torch.float64
    J = dense_J(ob)
    res = dict(model=a.model, control="toy2d_src/%s/N4_s123.json" % a.model, n=a.n, dtype="float64", device=str(ob.device))
    s2 = hs.s2_coords(A, B)
    p0 = s2.p().to(ob.device)
    res["value_vs_training_val_cost"] = dict(J=ob.value(p0), val_cost_logged=ctl["val_cost"], note="val_cost is on all val noises (n differs)")
    pert = p0 + 0.05 * torch.randn_like(p0)
    for tag, p in (("optimum", p0), ("perturbed", pert)):
        r = res[tag] = {}
        Hd = torch.autograd.functional.hessian(J, p)
        pl = p.clone().requires_grad_()
        gd = torch.autograd.grad(J(pl), pl)[0]
        r["dense_asymmetry"] = rel(Hd, Hd.T) if Hd.norm() > 0 else 0.0
        Q = torch.eye(len(p), dtype=torch.float64)
        h = ob.hessian(p, Q)
        Hf = h["G"] + h["S"]
        r["double_backward_hessian_vs_dense_rel"] = rel(Hf, Hd)
        hf = ob.hessian(p, Q, method="forward_over_reverse")
        r["for_vs_dense_rel"] = rel(hf["G"] + hf["S"], Hd)
        r["for_vs_double_backward_grad_bitwise"] = bool(torch.equal(hf["g"], h["g"]))
        r["for_asymmetry"] = rel(Hf, Hf.T)
        r["S_asymmetry"] = rel(h["S"], h["S"].T)
        r["grad_vs_dense_rel"] = rel(h["g"], gd)
        Jv, g = ob.gradient(p)[:2]
        r["reverse_grad_vs_dense_rel"] = rel(g, gd)
        v = torch.randn_like(p)
        v /= v.norm()
        Hv = Hd @ v
        r["hvp_for_rel"] = rel(ob.hvp(p, v)[1], Hv)
        r["hvp_double_backward_rel"] = rel(ob.hvp_double_backward(p, v)[1], Hv)
        r["fd_hvp_rel"] = {f"{s:g}": rel(ob.fd_hvp(p, v, s), Hv) for s in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)}
        # own coordinates: direct dense Hessian in theta vs the chain rule from p-space
        ta, tB, ts = (t.numpy() for t in hs.from_p(p.detach().cpu(), n, float(A[0])))
        for cs in (hs.s2_coords(ta, tB), hs.tableau_coords(ta, tB, ts)):
            Jt = lambda th: J(cs.p(th))  # noqa: E731
            Hth = torch.autograd.functional.hessian(Jt, cs.theta)
            Qc = hs.range_basis([cs.jac_hess()[0]])
            hc = ob.hessian(cs.p().to(ob.device), Qc)
            own = hs.own_hessian(cs, Qc, (hc["G"] + hc["S"] + (hc["G"] + hc["S"]).T) / 2, hc["g"])
            r[f"own_{cs.name}_vs_dense_rel"] = rel(own["H"], Hth)
    # A1 softmax coordinates (redundant shift direction): an ours-softmax point near the toy optimum
    dt = np.diff(-np.log(A[[0] + list(range(1, n + 1))]))
    sm = hs.softmax_history_coords(dt / dt.sum(), 0.1 * np.tril(np.random.default_rng(0).standard_normal((n, n)), -1), a0=A[0], a_end=A[-1])
    Jt = lambda th: J(sm.p(th).to(ob.device))  # noqa: E731
    Hth = torch.autograd.functional.hessian(Jt, sm.theta)
    Qc = hs.range_basis([sm.jac_hess()[0]])
    psm = sm.p().to(ob.device)
    hc = ob.hessian(psm, Qc)
    own = hs.own_hessian(sm, Qc, (hc["G"] + hc["S"] + (hc["G"] + hc["S"]).T) / 2, hc["g"])
    res["own_A1_softmax_vs_dense_rel"] = rel(own["H"], Hth)
    summ, _, _ = hs.analyze(own["H"].numpy(), own["g"].numpy(), own["JT"].numpy(), sm.names, ob.value(psm))
    res["A1_softmax_structural_null_dim"] = summ["structural_null_dim"]
    # analysis + quadratic check at the S2 optimum
    Q = hs.range_basis([s2.jac_hess()[0]])
    h = ob.hessian(p0, Q)
    own = hs.own_hessian(s2, Q, (h["G"] + h["S"] + (h["G"] + h["S"]).T) / 2, h["g"])
    summ, V, ev = hs.analyze(own["H"].numpy(), own["g"].numpy(), own["JT"].numpy(), s2.names, h["J"])
    vecs = {"top": V[:, np.argmax(np.abs(ev))], "bottom": V[:, np.argmin(np.abs(ev))]}
    summ["quadratic_check"] = hs.quadratic_check(ob, s2, own["H"].numpy(), own["g"].numpy(), h["J"], vecs)
    res["analysis_S2_optimum"] = summ
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "analysis_S2_optimum"}, indent=1))
    print(json.dumps({k: summ[k] for k in ("eigenvalues", "inertia", "cond_raw", "cond_jacobi", "grad_rel_J", "newton")}, indent=1))
    print(json.dumps(summ["quadratic_check"], indent=1))


if __name__ == "__main__":
    main()
