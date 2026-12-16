"""Task 1: why E4's Hessians (results/experiments/edm2_img512/active_set) were unreliable. One S2 optimum (FINAL B ema), the
deterministic val objective (256 val noises, mmd_patch as trained, fp64 kernel sums), nets fp32, TF32 off, math attention.
Parts (each fits a <= 1 h job; results are written after every step):
  hvp      exact forward-over-reverse Hv vs double backward vs central FD of exact gradients; gradient determinism (bitwise,
           same process), fp32 noise floor (gradient change under a 1-ulp fp32 control perturbation); clamp kink estimate;
           pixels at / beyond the clamp bounds. --noclamp: the same on the clamp-free decoder (diagnostic objective).
  fdcols   E4's estimator: Hessian columns (g(p + h e_i) - g(p - h e_i)) / 2h in S2 coordinates, --cols subset, --h.
All directions are in the control's own S2 coordinates theta (log a_1..a_N, B below the sub-diagonal), pushed to the tableau
coordinates p by J_T. Run from the repo root."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.func import jvp, vjp

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
import backbones  # noqa: E402
import hessian as hs  # noqa: E402

FD_STEPS = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5)


def rel(a, b):
    return float((a - b).norm() / b.norm())


def kink_estimate(ob, p, v, hs_list):
    """FD curvature contributed by pixels crossing the clamp bounds within +-h along v (linearised crossings):
    v'H_kink v (h) = (1/2h) sum over crossing pixels of s_b * dJ/dpixel * |dy|, s_b = +1 at 0, -1 at 1; y = clamp-free pixel,
    dy = its tangent along v, dJ/dpixel = cotangent of the clamped image."""
    Phi = ob.all_features(p)
    _, lam = ob.costate(Phi)
    acc = {h: dict(curv=0.0, crossings=0) for h in hs_list}
    for sl in ob.slices:
        x, dx = jvp(lambda t: ob.rollout(t, sl), (p,), (v,))
        y, dy = jvp(lambda u: hs.images(ob.bb, u, clamp=False), (x,), (dx,))
        pix = y.clamp(0, 1)
        lp = vjp(ob.features, pix)[1](lam[sl].float())[0]
        ady = dy.abs()
        for h in hs_list:
            lo = (y.abs() < h * ady)
            hi = ((y - 1).abs() < h * ady)
            c = (lp * ady * lo).sum() - (lp * ady * hi).sum()
            acc[h]["curv"] += float(c) / (2 * h)
            acc[h]["crossings"] += int(lo.sum() + hi.sum())
    return {f"{h:g}": acc[h] for h in hs_list}


def setup(a):
    bb = backbones.load(a.model)
    flags = hs.exact_mode(bb)
    ctl = json.loads((ROOT / a.control).read_text())
    A, B = np.array(ctl["a"]), np.array(ctl["B"])
    coords = hs.s2_coords(A, B)
    ob = hs.Objective(bb, B.shape[1], A[0], cost=a.cost, n=a.n, clamp=not a.noclamp, chunk=a.chunk)
    return bb, flags, ctl, coords, ob


def part_hvp(a, res, save):
    bb, flags, ctl, coords, ob = setup(a)
    res.update(train_flags_before_eval=flags, clamp=not a.noclamp, chunk=ob.chunk, gpu=torch.cuda.get_device_name())
    if a.model == "edm2":
        z, y = backbones.seeded_normal(torch.arange(2000000, 2000000 + len(ob.z)), (4, 64, 64), classes=1000)
        res["val_noise_equals_seeds_2000000"] = bool(torch.equal(z, ob.z))
    JT = coords.jac_hess()[0].cuda()
    p = coords.p().cuda()
    g0 = torch.Generator().manual_seed(0)
    vt = torch.randn(len(coords.theta), generator=g0, dtype=torch.float64).cuda()
    v = JT @ vt
    v /= v.norm()
    res["direction"] = "J_T v_theta / |.|, v_theta ~ N(0, I) seed 0 in S2 coordinates"
    t = time.time()
    J, g, _ = ob.gradient(p)
    torch.cuda.synchronize()
    res.update(J=J, J_logged_val_best=ctl.get("val_best"), t_gradient_s=time.time() - t, g_theta=(JT.T @ g).tolist(), g_p=g.tolist())
    save()
    if a.fd_only:
        return fd_sweep(a, res, save, ob, p, v, ob.hvp_double_backward(p, v)[1])
    J2, g2, _ = ob.gradient(p)
    res["determinism_same_process"] = dict(J_bitwise=J == J2, g_bitwise=bool(torch.equal(g, g2)), g_max_abs_diff=float((g - g2).abs().max()), g_rel=rel(g2, g))
    save()
    th32 = coords.theta.float()
    ulp = torch.from_numpy(np.spacing(th32.abs().numpy())).double() * torch.sign(torch.randn(len(th32), generator=g0, dtype=torch.float64))
    pu = coords.p(coords.theta + ulp).cuda()
    Ju, gu, _ = ob.gradient(pu)
    res["ulp_floor"] = dict(dtheta_max=float(ulp.abs().max()), dJ=Ju - J, g_rel_change=rel(gu, g), g_theta_rel_change=rel(JT.T @ gu, JT.T @ g),
                            g_abs_change=float((gu - g).norm()), Hv_scale_expected=None)
    save()
    t = time.time()
    gf, hv = ob.hvp(p, v)
    torch.cuda.synchronize()
    res["for"] = dict(t_s=time.time() - t, vHv=float(v @ hv), hv_norm=float(hv.norm()), g_vs_reverse_bitwise=bool(torch.equal(gf, g)), g_vs_reverse_rel=rel(gf, g))
    res["ulp_floor"]["Hv_scale_expected"] = float(hv.norm() * ulp.norm())
    save()
    torch.cuda.reset_peak_memory_stats()
    try:
        t = time.time()
        gd, hd = ob.hvp_double_backward(p, v)
        torch.cuda.synchronize()
        res["double_backward"] = dict(t_s=time.time() - t, vHv=float(v @ hd), rel_vs_for=rel(hd, hv), g_rel_vs_reverse=rel(gd, g), peak_GB=torch.cuda.max_memory_allocated() / 2 ** 30)
    except torch.OutOfMemoryError as e:
        res["double_backward"] = dict(error=str(e)[:200])
    torch.cuda.empty_cache()
    save()
    if not a.noclamp:
        res["pixels"] = ob.pixel_stats(p)
        save()
        t = time.time()
        res["kink"] = kink_estimate(ob, p, v, FD_STEPS)
        res["kink_t_s"] = time.time() - t
        save()
    else:
        res["pixels"] = ob.pixel_stats(p)
    fd_sweep(a, res, save, ob, p, v, hv)


def fd_sweep(a, res, save, ob, p, v, hv):
    res["fd"] = {}
    res.setdefault("reference", {})["vHv"] = float(v @ hv)
    for h in a.steps:
        t = time.time()
        hf = ob.fd_hvp(p, v, h)
        res["fd"][f"{h:g}"] = dict(rel_vs_for=rel(hf, hv), vHv=float(v @ hf), vHv_minus_for=float(v @ hf - v @ hv), t_s=time.time() - t)
        save()


def part_fdcols(a, res, save):
    bb, flags, ctl, coords, ob = setup(a)
    JT = coords.jac_hess()[0].cuda()
    p = coords.p().cuda()
    cols = [int(c) for c in a.cols.split(",")]
    res.update(h=a.h, cols=cols, names=coords.names, columns={})
    for i in cols:
        t = time.time()
        e = torch.zeros(len(coords.theta), dtype=torch.float64)
        e[i] = a.h
        gp = JT.T @ ob.gradient(coords.p(coords.theta + e).cuda())[1]
        gm = JT.T @ ob.gradient(coords.p(coords.theta - e).cuda())[1]
        res["columns"][str(i)] = dict(col=((gp - gm) / (2 * a.h)).tolist(), t_s=time.time() - t)
        save()


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("part", choices=["hvp", "fdcols"])
    pa.add_argument("--model", default="edm2")
    pa.add_argument("--control", default="results/experiments/final_ours/edm2/controls/finB_N4_s123_ema.json")
    pa.add_argument("--cost", default="train")
    pa.add_argument("--n", type=int, default=256)
    pa.add_argument("--chunk", type=int, default=None)
    pa.add_argument("--noclamp", action="store_true")
    pa.add_argument("--fd-only", action="store_true", help="hvp part: exact Hv then the FD sweep only")
    pa.add_argument("--steps", default=",".join(map(str, FD_STEPS)))
    pa.add_argument("--cols", default="")
    pa.add_argument("--h", type=float, default=3e-3)
    pa.add_argument("--out", required=True)
    a = pa.parse_args()
    a.steps = [float(s) for s in a.steps.split(",")]
    res = dict(args=vars(a))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def save():
        res["wall_s"] = time.time() - t0
        out.write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k not in ("g_p", "g_theta", "columns")}), flush=True)

    with hs.math_attention():
        dict(hvp=part_hvp, fdcols=part_fdcols)[a.part](a, res, save)
    save()


if __name__ == "__main__":
    main()
