"""fp64 toy validation of hessian.scaled_curvature: the fitted ball curvature A(r) -> the exact own-coordinate Hessian as
r -> 0 (S2 coordinates; A1 softmax coordinates through the effective-subspace basis). Run from the repo root."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hessian as hs  # noqa: E402
from validate_toy import dense_J, fp64_toy  # noqa: E402

bb = fp64_toy("toy_moons_flow")
ctl = json.loads((ROOT / "results/experiments/toy2d_src/toy_moons_flow/N4_s123.json").read_text())
A, B = np.array(ctl["a"]), np.array(ctl["B"])
ob = hs.Objective(bb, 4, A[0], cost="points", n=256)
ob.z, ob.dtype = ob.z.double(), torch.float64
J = dense_J(ob)
res = {}
dt = np.diff(-np.log(A))
systems = dict(S2=hs.s2_coords(A, B), A1=hs.softmax_history_coords(dt / dt.sum(), 0.1 * np.tril(np.random.default_rng(0).standard_normal((4, 4)), -1), A[0], A[-1]))
for name, c in systems.items():
    Hx = torch.autograd.functional.hessian(lambda th: J(c.p(th)), c.theta).numpy()
    JT = c.jac_hess()[0].numpy()
    basis = hs._orth(JT.T, 1e-8)
    r_out = res[name] = dict(P=len(c.theta), effective_dim=basis.shape[1], exact_eig=np.linalg.eigvalsh(basis.T @ Hx @ basis).tolist())
    for r in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3):
        f = hs.scaled_curvature(ob, c, r, basis=basis, bootstrap=50)
        Hf = np.array(f["H"])
        Pe = basis @ basis.T
        r_out[f"{r:g}"] = dict(rel_err=float(np.linalg.norm(Hf - Pe @ Hx @ Pe) / np.linalg.norm(Pe @ Hx @ Pe)), even_residual_rel=f["even_residual_rel"],
                               evaluations=f["evaluations"], eig=f["eig"])
        print(name, r, r_out[f"{r:g}"]["rel_err"], f["even_residual_rel"], flush=True)
(ROOT / "results/experiments/second_order/out/validate_scaled.json").write_text(json.dumps(res, indent=1))
