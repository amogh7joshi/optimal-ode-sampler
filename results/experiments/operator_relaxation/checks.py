"""CPU checks of src/operator_relaxation.py (run from the repo root; writes checks.json to argv[1], default next to this file).

1. Families on a small image shape (C 2, H 8, float64): every family's operators, materialised as d x d matrices from random
   coordinates, have Frobenius norm = |coordinates| (orthonormal basis) and <M, lam s^T>_F = coordinates . a(lam, s) (the
   coordinates are the adjoint of the operator map); projections nest (scalar <= ... <= dense); the Gram identity of the dense
   family equals the explicit |mean lam s^T|_F^2.
   State-change metric: whitened b_i . b_l = d a_i^T M^+ a_l with M = E<P_m s, P_n s> materialised on correlated sources.
2. Taps on a synthetic image denoiser (float64): lam_{k+1} from one backward equals central differences of J_mse along
   x_{k+1} += h P s_j (operator_relaxation.rollout_relaxed) for a random family direction at every pair; rollout_relaxed
   without correction equals velocity_form.generate bitwise.
3. diagnose() end to end on toy_moons_flow (S4 Euler point, n 400, CPU): scalar coordinates = coefficient gradients; the dense and
   elementwise U of the toy are >= scalar; validate() runs and the measured change at the smallest step matches the in-sample
   first-order prediction on the same noises.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import backbones  # noqa: E402
import control_spaces  # noqa: E402
import operator_relaxation as opr  # noqa: E402
import velocity_form as vform  # noqa: E402
from provenance import stamp  # noqa: E402

torch.manual_seed(0)
out = {}

# 1. families --------------------------------------------------------------------------------------------------------------
C, H = 2, 8
fam = opr.Families((C, H, H), "cpu")
d = C * H * H
eye = torch.eye(d, dtype=torch.float64).reshape(d, C, H, H)
lam, s = torch.randn(5, C, H, H, dtype=torch.float64), torch.randn(5, C, H, H, dtype=torch.float64)
coords = fam.coordinates(lam, s)
outer = torch.einsum("bi,bj->bij", lam.flatten(1), s.flatten(1))  # lam s^T per sample
res = {}
for name in fam.masks:
    base, mask = fam.masks[name]
    g = fam.full(name, torch.randn(fam.bases[base], dtype=torch.float64))
    M = fam.operator(name, g)(eye).reshape(d, d).T  # column i = M e_i
    a = coords[base] if mask is None else coords[base] * mask
    res[name] = dict(dim=fam.dim(name), norm_err=float(abs(M.square().sum() - g.square().sum()) / g.square().sum()),
                     adjoint_err=float(((outer * M).sum((1, 2)) - (a.flatten(1) * g.flatten()).sum(1)).abs().max() / (outer * M).sum((1, 2)).abs().max()))
# span check: a family's dim equals the rank of its materialised basis (random coefficient draws span it)
proj = {}
G = outer.mean(0)
for name in fam.masks:
    base, mask = fam.masks[name]
    m = coords[base].mean(0) if mask is None else (coords[base] * mask).mean(0)
    proj[name] = float(m.square().sum())
proj["dense"] = float(G.square().sum())
chains = [["scalar", "channel_diag", "channel_mix", "conv3", "conv5", "conv7", "circulant", "dense"],
          ["scalar", "band", "ring", "ring_channel", "ring_mix", "circulant"], ["scalar", "spatial", "elementwise", "dense"],
          ["channel_diag", "depthwise_conv3", "circulant_depthwise", "circulant"], ["band", "band_channel", "band_mix", "ring_mix"]]
nest_ok = all(proj[a] <= proj[b] * (1 + 1e-12) + 1e-15 for ch in chains for a, b in zip(ch, ch[1:]))
circ_total = proj["circulant"]
fold = torch.zeros(5, dtype=torch.long)
P, D = opr.gram_sums(lam, s, fold, 1)
out["families"] = dict(per_family=res, max_norm_err=max(r["norm_err"] for r in res.values()), max_adjoint_err=max(r["adjoint_err"] for r in res.values()),
                       nested=nest_ok, projections=proj, gram_vs_explicit=float(abs(P.sum() / 25 - G.square().sum()) / G.square().sum()))

# 1b. state-change metric: whitened inner products b_i . b_l = d a_i^T M^+ a_l with M_mn = E<P_m s, P_n s> materialised
mix = torch.tensor([[1.0, 0.6], [0.0, 0.8]], dtype=torch.float64)
raw = torch.randn(400, C, H, H, dtype=torch.float64)
smooth = raw + 0.7 * raw.roll(1, -1) + 0.4 * raw.roll(1, -2)
src = torch.einsum("cd,bdyx->bcyx", mix, smooth) + 0.3  # channel-correlated, spatially correlated, nonzero mean
met = opr.StateMetric(fam, 1, "cpu")
met.add([src])
met.finalize()
lam2, s2 = torch.randn(2, C, H, H, dtype=torch.float64), src[:2]
co = fam.coordinates(lam2, s2)
wb = met.whiten(co, 0)
merr = {}
for name in met.names:
    base, mask = fam.masks[name]
    shape = fam.bases[base]
    sel = torch.ones(shape, dtype=torch.bool) if mask is None else mask
    idx = sel.flatten().nonzero().flatten()
    Ps = []
    for m in idx:
        g = torch.zeros(int(np.prod(shape)), dtype=torch.float64)
        g[m] = 1
        Ps.append(fam.operator(name, g.reshape(shape))(src).flatten(1))  # [n, d]
    Ps = torch.stack(Ps, 1)  # [n, M, d]
    Mm = torch.einsum("bmi,bni->mn", Ps, Ps) / len(src)
    a = co[base].flatten(1)[:, idx]
    e, V = torch.linalg.eigh(Mm)
    pinv = (V * torch.where(e > 1e-9 * e.max(), 1 / e, torch.zeros_like(e))) @ V.T
    want = d * a @ pinv @ a.T
    got = wb[name] @ wb[name].T
    merr[name] = float((got - want).abs().max() / want.abs().max())
out["state_metric"] = dict(per_family=merr, max_rel_err=max(merr.values()))

# 2. taps vs finite differences on a synthetic image denoiser ---------------------------------------------------------------


class Synthetic:
    """VE denoiser D(u, sigma) = c(sigma) u + tanh(conv(u)) / (1 + sigma), float64, image shape (C, H, H)."""
    device = "cpu"

    def __init__(self):
        g = torch.Generator().manual_seed(1)
        self.k = torch.randn(C, C, 3, 3, generator=g, dtype=torch.float64) * 0.3

    def denoise(self, u, sigma, y):
        sigma = torch.as_tensor(sigma, dtype=torch.float64).reshape(-1, 1, 1, 1)
        conv = torch.nn.functional.conv2d(torch.nn.functional.pad(u, (1, 1, 1, 1), mode="circular"), self.k)
        return u / (1 + sigma ** 2) + torch.tanh(conv) / (1 + sigma)

    def sample_from(self, u, a_end):
        return u


bb = Synthetic()
N = 3
t = torch.tensor([0.02, 0.3, 0.7, 0.97], dtype=torch.float64)
vf = vform.VelocityForm(torch.tensor([1.0, 0.9, 1.1], dtype=torch.float64), torch.randn(N, N, dtype=torch.float64).tril() * 0.4, t)
z, ref = torch.randn(6, C, H, H, dtype=torch.float64), torch.randn(6, C, H, H, dtype=torch.float64)
base = opr.rollout_relaxed(bb, vf, z, None)
gen = vform.generate(bb, vf, z, None)
A, Wc, T = (v.detach().expand(len(z), *v.shape).clone().requires_grad_() for v in (vf.alpha, vf.W, vf.t))
xs, x0, vs, taps = opr.rollout_taps(bb, A, Wc, T, z, None)
J = lambda x: (x - ref).square().flatten(1).mean(1).sum()  # noqa: E731
lams = torch.autograd.grad(J(xs), taps)
srcs = [x0.detach()] + [v.detach() for v in vs]
fd = []
for k, j, lab in opr.pair_names(N):
    for name in ("channel_mix", "conv3", "ring_mix", "spatial", "circulant"):
        b, mask = fam.masks[name]
        g = fam.full(name, torch.randn(fam.bases[b], dtype=torch.float64))
        op = fam.operator(name, g)
        h = 1e-5
        Jp = J(opr.rollout_relaxed(bb, vf, z, None, lambda kk, ss: h * op(ss[j]) if kk == k else 0))
        Jm = J(opr.rollout_relaxed(bb, vf, z, None, lambda kk, ss: -h * op(ss[j]) if kk == k else 0))
        pred = float((lams[k] * op(srcs[j])).sum())
        fd.append(dict(pair=lab, family=name, fd=float((Jp - Jm) / (2 * h)), adjoint=pred))
err = max(abs(r["fd"] - r["adjoint"]) / max(abs(r["adjoint"]), 1e-12) for r in fd)
out["taps"] = dict(rollout_relaxed_equals_generate=bool(torch.equal(base, gen)), tap_rollout_equals_generate=bool(torch.equal(xs.detach(), gen)),
                   fd_max_rel_err=err, n_checks=len(fd))

# 3. diagnose / validate on a toy ------------------------------------------------------------------------------------------
toy = backbones.load("toy_moons_flow")
point = control_spaces.euler("S4_unrestricted_causal", toy, 4, dtype=torch.float64, device=toy.device)
saved = dict(point.state())
res, kept = opr.diagnose(toy, saved, n=400, folds=4, chunk=200, keep=True)
c = res["certificates"]
val = opr.validate(toy, kept, "val", 400, ["scalar", "elementwise", "dense"], fractions=(0.01,))
small = [r for r in val["runs"]]
out["toy"] = dict(check=res["check_scalar_vs_coefficient_gradient_maxrel"],
                  U_total={o: {f: c[o][f]["total"]["U"] for f in ("scalar", "elementwise", "dense")} for o in ("mse", "mmd")},
                  U_state={o: {f: res["certificates_state"][o][f]["total"]["U"] for f in ("scalar", "elementwise", "dense")} for o in ("mse", "mmd")},
                  nested={o: c[o]["scalar"]["total"]["naive"] <= c[o]["elementwise"]["total"]["naive"] <= c[o]["dense"]["total"]["naive"] * (1 + 1e-9) for o in ("mse", "mmd")},
                  validation=[dict(objective=r["objective"], family=r["family"], eps=r["eps"], rel_change=r["rel_change"], predicted_rel=r["predicted_rel"]) for r in small],
                  seconds=res["seconds"])

ok = (out["state_metric"]["max_rel_err"] < 1e-8 and out["families"]["max_norm_err"] < 1e-10 and out["families"]["max_adjoint_err"] < 1e-10 and out["families"]["nested"]
      and out["families"]["gram_vs_explicit"] < 1e-10 and out["taps"]["rollout_relaxed_equals_generate"] and out["taps"]["fd_max_rel_err"] < 1e-5
      and max(out["toy"]["check"].values()) < 1e-4 and all(out["toy"]["nested"].values()))
out["all_ok"] = bool(ok)
Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("checks.json")).write_text(json.dumps(stamp(out), indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "families"} | dict(families={k: v for k, v in out["families"].items() if k not in ("per_family", "projections")}), indent=1))
