"""Exact Hessian of the deterministic validation objective at a learned control, in its own training coordinates (src/hessian.py).

python scripts/hessian.py --model edm2 --control results/experiments/final_ours/edm2/controls/finB_N4_s123_ema.json --out J.json
python scripts/hessian.py --model edm2 --control <S2 control> --coords own,A3,A2 --out J.json   (same point, three coordinate systems)

--coords: own (the coordinates the control was trained in; see hessian.own_coords) plus any of A3 (GS tableau coordinates:
log a, B, log tau), A2 (official GS raw parameters at the same tableau), S2. H_p is applied to a basis of the union of
their ranges (A3 = the whole tableau space). --cost auto: cls for historical EDM2 CLS-MMD controls (objective "mmd"),
else the backbone's training cost. Output: Q^T H_p Q (G + S), its asymmetry, gradient determinism across passes, and per
coordinate system the Hessian, gradient, analysis (hessian.analyze) and, for own, the quadratic-model check.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import backbones  # noqa: E402
import hessian as hs  # noqa: E402
from provenance import stamp  # noqa: E402


def auto_cost(saved: dict, model: str) -> str:
    if model == "edm2" and (saved.get("objective") == "mmd" or "dt" in saved):
        return "cls"
    return "train"


def scaled(a, res, systems, own, bb, cost, out, log, t0):
    """--scaled-radii: quadratic model of J over spheres of radius r in each requested coordinate system (hessian.scaled_curvature),
    on the effective subspace (row space of J_T), then hessian.analyze on the fitted curvature and slope."""
    ob = hs.Objective(bb, own.n, own.a0, cost=cost, split=a.split, n=a.n, chunk=a.chunk)
    res["scaled"] = {}
    for k, c in systems.items():
        if a.scaled_systems and k not in a.scaled_systems.split(","):
            continue
        JT = c.jac_hess()[0].numpy()
        basis = hs._orth(JT.T, a.tol_null)
        for r in (float(x) for x in a.scaled_radii.split(",")):
            log(f"{k} {c.name}: scaled curvature r={r:g}, effective dim {basis.shape[1]}")
            fit = hs.scaled_curvature(ob, c, r, basis=basis, oversample=a.oversample, seed=a.seed, log=log)
            summ = hs.analyze(np.array(fit["H"]), np.array(fit["g"]), JT, c.names, fit["J0"], a.tol_null)[0]
            res["scaled"][f"{k}_r{r:g}"] = dict(name=c.name, names=c.names, fit=fit, analysis=summ)
            log(f"{k} r={r:g}: {fit['evaluations']} J evals, even residual {fit['even_residual_rel']:.3g}, rms sample change {fit['rms_sample_change']['mean']:.3g}, "
                f"inertia {summ['inertia']} cond raw {summ['cond_raw']:.3g} jacobi {summ['cond_jacobi']:.3g}")
            res["wall_s"] = time.time() - t0
            out.write_text(json.dumps(stamp(res), indent=1))
    log("done")


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--model", required=True)
    pa.add_argument("--control", required=True)
    pa.add_argument("--coords", default="own")
    pa.add_argument("--cost", default="auto", choices=["auto", "train", "cls"])
    pa.add_argument("--split", default="val")
    pa.add_argument("--n", type=int, default=256)
    pa.add_argument("--chunk", type=int, default=None)
    pa.add_argument("--tol-null", type=float, default=1e-8)
    pa.add_argument("--no-quad", action="store_true")
    pa.add_argument("--method", default="double_backward", choices=["double_backward", "forward_over_reverse"])
    pa.add_argument("--no-euler", action="store_true")
    pa.add_argument("--scaled-radii", default="", help="comma list of radii r: quadratic fit of J over spheres of radius r in own coordinates instead of the AD Hessian")
    pa.add_argument("--scaled-systems", default="", help="scaled: subset of --coords to fit (default all)")
    pa.add_argument("--oversample", type=float, default=2.0, help="scaled: directions = oversample x d(d+1)/2")
    pa.add_argument("--seed", type=int, default=0, help="scaled: direction sampling seed")
    pa.add_argument("--pixel-stats", action="store_true", help="fraction of clamp-free decoded pixels at or beyond [0, 1]")
    pa.add_argument("--map-only", action="store_true", help="coordinate maps, ranks and J only (no Hessian)")
    pa.add_argument("--out", required=True)
    a = pa.parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)  # noqa: E731
    saved = json.loads(Path(a.control).read_text())
    cost = auto_cost(saved, a.model) if a.cost == "auto" else a.cost
    bb = backbones.load(a.model)
    res = dict(args=vars(a), cost=cost, control=a.control, logged_val=saved.get("val_best", saved.get("val_cost")))
    with hs.math_attention():
        own = hs.own_coords(saved, bb)
        res["train_flags_before_eval"] = hs.exact_mode(bb)  # after own_coords: the structure import changes TF32 flags
        A, B, S = (t.detach().cpu() for t in own.tab(own.theta))
        systems = {"own": own}
        for k in a.coords.split(","):
            if k != "own":
                systems[k] = hs.coords_at(k, A, B, S, bb)
        hs.exact_mode(bb)
        p = own.p().cuda()
        res["systems"] = {k: dict(name=c.name, P=len(c.theta), p_mismatch=float((c.p().cuda() - p).abs().max()),
                                  gs_solve_err=getattr(c, "gs_solve_err", None)) for k, c in systems.items()}
        log(f"coordinate systems {res['systems']}")
        if a.scaled_radii:
            return scaled(a, res, systems, own, bb, cost, out, log, t0)
        derivs = {k: c.jac_hess() for k, c in systems.items()}
        Q = hs.range_basis([d[0] for d in derivs.values()], a.tol_null).cuda()
        res["Q_rank"] = Q.shape[1]
        res["ranks"] = {k: int(torch.linalg.matrix_rank(d[0], rtol=a.tol_null)) for k, d in derivs.items()}
        if a.map_only:
            ob = hs.Objective(bb, own.n, own.a0, cost=cost, split=a.split, n=a.n, chunk=a.chunk)
            res["J"] = ob.value(p)
            res["J_by_system"] = {k: ob.value(c.p().cuda()) for k, c in systems.items()}
            res["T2_norms"] = {k: float(d[1].norm()) for k, d in derivs.items()}
            res["wall_s"] = time.time() - t0
            out.write_text(json.dumps(stamp(res), indent=1))
            log(json.dumps(res))
            return
        ob = hs.Objective(bb, own.n, own.a0, cost=cost, split=a.split, n=a.n, chunk=a.chunk)
        log(f"objective cost={cost} n={len(ob.z)} chunk={ob.chunk}; {Q.shape[1]} directions in p (dim {len(p)})")
        if a.pixel_stats:
            res["pixels"] = ob.pixel_stats(p)
            log(f"pixels {res['pixels']}")
        h = ob.hessian(p, Q, log=log, method=a.method)
        M = h["G"] + h["S"]
        res.update(J=h["J"], t_hessian_s=time.time() - t0, g_p=h["g"].tolist(), g_passes_max_abs_diff=h["g_passes_max_abs_diff"],
                   M_asymmetry=float((M - M.T).norm() / M.norm()), S_asymmetry=float((h["S"] - h["S"].T).norm() / h["S"].norm()),
                   G_over_S_norm=float(h["G"].norm() / h["S"].norm()), Q=Q.cpu().tolist(), G=h["G"].cpu().tolist(), S=h["S"].cpu().tolist())
        Ms = (M + M.T) / 2
        log(f"J {h['J']:.6g} asym {res['M_asymmetry']:.2e} grad passes max diff {h['g_passes_max_abs_diff']:.2e}")
        g_euler = {}
        if not a.no_euler:
            eul = {k: hs.euler_coords(c, bb) for k, c in systems.items()}
            hs.exact_mode(bb)
            pe = next(iter(eul.values())).p().cuda()
            _, gpe, _ = ob.gradient(pe)
            for k, c in eul.items():
                g_euler[k] = (c.jac_hess()[0].to(gpe).T @ gpe).cpu().numpy() if c is not None else None
            res["J_euler"] = ob.value(pe)
        res["coords"] = {}
        for k, c in systems.items():
            oh = hs.own_hessian(c, Q, Ms, h["g"], derivs[k])
            H, g, JT = (oh[x].cpu().numpy() for x in ("H", "g", "JT"))
            summ, V, ev = hs.analyze(H, g, JT, c.names, h["J"], a.tol_null, g_euler.get(k))
            summ.update(name=c.name, theta=c.theta.tolist(), names=c.names, H=H.tolist(), g=g.tolist(), range_residual=oh["range_residual"])
            if k == "own" and not a.no_quad:
                vecs = {"stiff": V[:, int(np.argmax(np.abs(ev)))], "sloppy": V[:, int(np.argmin(np.abs(ev)))]}
                if (ev < 0).any():
                    vecs["most_negative"] = V[:, int(np.argmin(ev))]
                summ["quadratic_check"] = hs.quadratic_check(ob, c, H, g, h["J"], vecs)
            res["coords"][k] = summ
            log(f"{k} {c.name}: inertia {summ['inertia']} cond raw {summ['cond_raw']:.3g} jacobi {summ['cond_jacobi']:.3g} "
                f"|g|/J {summ['grad_rel_J']:.3g} newton len {summ['newton']['length']:.3g} pred dec/J {summ['newton']['predicted_decrease_rel_J']:.3g}")
            out.write_text(json.dumps(stamp(res), indent=1))
    res["wall_s"] = time.time() - t0
    out.write_text(json.dumps(stamp(res), indent=1))
    log("done")


if __name__ == "__main__":
    main()
