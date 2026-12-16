"""Second-order analysis of a learned control at its optimum (docs/cribs/DIRECTIVE_SECOND_ORDER.md; scripts/hessian.py).

Objective. J = MMD^2(phi(x), bank) of the final samples x of the first n noises of a split (default: the 256 val noises),
phi the training features, kernel sums in fp64. Networks in fp32, TF32 off, deterministic cuDNN, eval mode, attention by
its defining formula (math_attention), DINOv2 without xFormers (exact_mode). Costs: "train" = backbone.cost() (image
backbones: objective.DinoCost, [CLS ; mean patch]; toys: PointCost), "cls" = the CLS-only cubic MMD of the historical EDM2
runs (oc_edm2.decode_feats(patch=False) against refs_ours/bank.pt: structure arms, as_full_*). clamp=False drops the pixel
clamp(0, 1) of the decoder (diagnostic only; not the trained objective).

Tableau coordinates p (the structure study's arm A3: the GS class in non-redundant coordinates), a_0 fixed:
    p = [log a_1..a_N, B[k, j] (k = 1..N, j < k, row major), log s_0..s_{N-1}],
sampler u_k = a_k z + sum_{j<k} B[k, j] D(u_j, s_j), sample = backbone.sample_from(u_N, a_N) (tableau.rollout).
A control's own training coordinates theta map to p by a smooth map T (Coordinates.tab). Chain rule, exact:
    H_theta = J_T^T H_p J_T + sum_m (dJ/dp_m) d^2 T_m / dtheta^2.
H_p is applied only to an orthonormal basis Q of the union of range(J_T) over the requested coordinate systems.

Exact Hessian-vector products: forward-over-reverse (torch.func.jvp of torch.func.vjp), per sample chunk, in two stages
(rollout R: p -> x, decoder + features Phi: x -> phi) so their graphs are never alive together:
    x, dx = jvp(R, p, q);  (dphi, mu, dmu) = jvp of (Phi, vjp_Phi(lam)) at (x, lam) along (dx, dlam);
    (g, Hq) = jvp of vjp_R(mu) at (p, mu) along (q, dmu),
lam = dMMD/dphi over all samples (fp64), dlam = (d^2 MMD / dphi^2) dphi (fp64 double backward on the features).
hessian(): H = G + S with dlam = 0 in the network passes: S = sum_c d^2 (lam_c . phi_c) / dp^2 (lam held fixed),
G = (J_phi Q)^T K (J_phi Q) (Gauss-Newton term; J_phi Q is the forward tangent of the same pass), one pass per direction.
hvp(): the full product in one direction (dlam != 0; two sweeps). hvp_double_backward(): autograd create_graph reference.
fd_hvp(): central differences of exact gradients. Every pass also returns the gradient (bitwise run-to-run check).

Analysis (analyze()): own-coordinate Hessian, structural null space null(J_T) (redundant coordinates: A1's softmax shift,
GS's dead / redundant parameters) separated out, eigen-decomposition, inertia, raw condition number and the Jacobi-rescaled
one (D^-1/2 H D^-1/2, D = diag|H|) on the effective subspace, Newton step -H^-1 g (length, predicted decrease), stiff and
sloppy directions with their coordinate loadings. quadratic_check(): J at theta + t v for eigenvectors v, against the
quadratic model.
"""
import contextlib
import sys
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

os.environ.setdefault("XFORMERS_DISABLED", "1")  # before DINOv2 is imported: xFormers attention has no forward-mode AD

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import jvp, vjp

import endpoint
import objective as obj
import tableau

ROOT = Path(__file__).resolve().parents[1]
EDM2_REFS = ROOT / "results" / "experiments" / "edm2_img512" / "refs_ours"
EDM2_LOG_MAX, EDM2_LOG_MIN = math.log(80.0), math.log(0.002)


# ---- numerics ------------------------------------------------------------------------------------------------------------

def sdpa_math(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """F.scaled_dot_product_attention by its defining formula: forward-mode and double-backward safe, deterministic."""
    assert dropout_p == 0.0, "attention dropout in an evaluation pass"
    if enable_gqa and key.shape[-3] != query.shape[-3]:
        key = key.repeat_interleave(query.shape[-3] // key.shape[-3], -3)
        value = value.repeat_interleave(query.shape[-3] // value.shape[-3], -3)
    scale = 1 / math.sqrt(query.shape[-1]) if scale is None else scale
    w = query @ key.transpose(-2, -1) * scale
    if is_causal:
        keep = torch.ones(query.shape[-2], key.shape[-2], dtype=torch.bool, device=query.device).tril()
        w = w.masked_fill(~keep, float("-inf"))
    if attn_mask is not None:
        w = w.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else w + attn_mask
    return w.softmax(-1) @ value


@contextlib.contextmanager
def math_attention():
    """Route F.scaled_dot_product_attention (diffusers VAE, timm SiT, DINOv2) through sdpa_math."""
    orig = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = sdpa_math
    try:
        yield
    finally:
        F.scaled_dot_product_attention = orig


def exact_mode(backbone) -> dict:
    """fp32 nets, no TF32 (endpoint.strict), deterministic cuDNN, every module in eval mode; returns the prior train flags."""
    endpoint.strict(backbone)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    flags = {}
    for k, v in vars(backbone).items():
        if isinstance(v, torch.nn.Module):
            flags[k] = any(m.training for m in v.modules())
            v.eval()
    return flags


# ---- features and costs --------------------------------------------------------------------------------------------------

class ClsFeatures(obj.Features):
    """L2-normalised DINOv2-B/14 CLS token: the historical EDM2 cost (oc_edm2.decode_feats, patch=False)."""

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(images.float(), size=(224, 224), mode="bicubic", antialias=True, align_corners=False)
        return F.normalize(self.net.forward_features((x - self.mean) / self.std)["x_norm_clstoken"].float(), dim=-1)


def images(backbone, x: torch.Tensor, clamp: bool = True) -> torch.Tensor:
    """backbone.images, optionally without the final clamp(0, 1) (diagnostic)."""
    if clamp:
        return backbone.images(x)
    kind = type(backbone).__name__
    if kind == "Edm2":
        return backbone.vae.decode((x - backbone.bias) / backbone.scale)["sample"]
    if kind == "LatentFlow":
        return backbone.vae.decode(x / 0.18215).sample / 2 + 0.5
    if kind == "PixelEdm":
        return x / 2 + 0.5
    raise ValueError(f"no clamp-free decoder for {kind}")


def point_ksum(p: torch.Tensor, q: torch.Tensor, bandwidths, chunk: int = 256) -> torch.Tensor:
    total = 0
    for part in p.split(chunk):
        d = (part[:, None, :] - q[None]).square().sum(-1)
        total = total + sum(torch.exp(-d / (2 * b * b)).sum() for b in bandwidths)
    return total


def point_mmd(x: torch.Tensor, y: torch.Tensor, bandwidths, yy: torch.Tensor | None = None) -> torch.Tensor:
    """objective.PointCost.mmd without cdist (twice differentiable): unbiased multi-bandwidth Gaussian MMD^2; yy = the
    bank-bank term (y fixed: computed once)."""
    n, m, k = len(x), len(y), len(bandwidths)
    if yy is None:
        yy = (point_ksum(y, y, bandwidths) - m * k) / (m * (m - 1))
    return (point_ksum(x, x, bandwidths) - n * k) / (n * (n - 1)) + yy - 2 * point_ksum(x, y, bandwidths) / (n * m)


# ---- tableau coordinates p -----------------------------------------------------------------------------------------------

def strict_lower(n: int) -> list[tuple[int, int]]:
    """(k, j), k = 1..N, j < k, row major: the B entries of p."""
    return [(k, j) for k in range(1, n + 1) for j in range(k)]


def p_names(n: int) -> list[str]:
    return [f"log a_{k}" for k in range(1, n + 1)] + [f"B[{k},{j}]" for k, j in strict_lower(n)] + [f"log s_{k}" for k in range(n)]


def to_p(a: torch.Tensor, B: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    n = len(s)
    rows, cols = zip(*strict_lower(n))
    return torch.cat([a[1:].log(), B[list(rows), list(cols)], s.log()])


def from_p(p: torch.Tensor, n: int, a0: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, cols = zip(*strict_lower(n))
    a = torch.cat([p.new_full((1,), a0), p[:n].exp()])
    B = p.new_zeros(n + 1, n).index_put((torch.tensor(rows, device=p.device), torch.tensor(cols, device=p.device)), p[n:n + len(rows)])
    return a, B, p[n + len(rows):].exp()


def p_dim(n: int) -> int:
    return 2 * n + n * (n + 1) // 2


# ---- coordinate systems --------------------------------------------------------------------------------------------------

@dataclass
class Coordinates:
    """A control's own coordinates: point theta (fp64), names, tab(theta) -> (a, B, s) fp64 (a[0] = a0), optional euler
    point (the training start in these coordinates) and optional derivatives(theta) -> (J_T, d2T) override (else torch.func)."""

    name: str
    theta: torch.Tensor
    names: list[str]
    tab: Callable
    a0: float
    euler: torch.Tensor | None = None
    derivatives: Callable | None = None

    @property
    def n(self) -> int:
        return self.tab(self.theta)[2].numel()

    def p(self, theta: torch.Tensor | None = None) -> torch.Tensor:
        return to_p(*self.tab(self.theta if theta is None else theta))

    def jac_hess(self) -> tuple[torch.Tensor, torch.Tensor]:
        """J_T = dp/dtheta [P_p, P] and d2T = d^2 p / dtheta^2 [P_p, P, P] at theta (fp64)."""
        if self.derivatives is not None:
            return self.derivatives(self.theta)
        J = torch.func.jacfwd(self.p)(self.theta)
        T2 = torch.func.jacfwd(torch.func.jacfwd(self.p))(self.theta)
        return J, T2


def tableau_coords(a, B, s, name: str = "A3_tableau") -> Coordinates:
    """p itself (structure arm A3, CONS ()): log a_1..a_N, every strictly-lower B, log tau."""
    a, B, s = (torch.as_tensor(np.asarray(v, np.float64)) for v in (a, B, s))
    n, a0 = len(s), float(a[0])
    return Coordinates(name, to_p(a, B, s), p_names(n), lambda th: from_p(th, n, a0), a0)


def s2_coords(a, B, end: float | None = None, name: str = "S2_full_history") -> Coordinates:
    """S2_full_history (tableau.Tableau; structure arms A4no2 and, with end, A4all; FINAL A/B): log a_1..a_N (a_N fixed at end
    if given), B below the sub-diagonal (row major); B[k, k-1] = 1 - a_k/a_0 - the rest of row k; s = a[:N]."""
    a, B = (torch.as_tensor(np.asarray(v, np.float64)) for v in (a, B))
    n, a0 = B.shape[1], float(a[0])
    below = [(k, j) for k in range(2, n + 1) for j in range(k - 1)]
    nl = n if end is None else n - 1
    rows, cols = (torch.tensor(v) for v in zip(*below))
    sub = (torch.arange(1, n + 1), torch.arange(n))

    def tab(th):
        parts = [th.new_full((1,), a0), th[:nl].exp()] + ([] if end is None else [th.new_full((1,), float(end))])
        aa = torch.cat(parts)
        Bf = th.new_zeros(n + 1, n).index_put((rows.to(th.device), cols.to(th.device)), th[nl:])
        Bs = Bf.index_put((sub[0].to(th.device), sub[1].to(th.device)), 1 - aa[1:] / a0 - Bf[1:].sum(1))
        return aa, Bs, aa[:n]

    theta = torch.cat([a[1:nl + 1].log(), B[rows, cols]])
    names = [f"log a_{k}" for k in range(1, nl + 1)] + [f"B[{k},{j}]" for k, j in below]
    return Coordinates(name, theta, names, tab, a0)


def softmax_history_coords(dt, C, a0: float = 80.0, a_end: float = 0.002, mask=None, name: str = "A1_softmax_full_history") -> Coordinates:
    """oc_edm2 coordinates (as_full_* = structure arm A1; with mask = the S1 history band, the historical S1 + fixed_endpoint):
    step logits w (sigma grid exp(log a0 + cumsum(softmax(w)) (log a_end - log a0))) and C[k, j], j < k (masked entries
    only); denoiser weights of step k: [C[k, :k], 1 - sum C[k, :k]]; s = sigma[:N]. The softmax shift w + c 1 is an exact
    redundancy (structural null direction)."""
    n = len(dt)
    C = np.asarray(C, np.float64)
    free = [(k, j) for k in range(n) for j in range(k) if mask is None or mask[k][j]]
    lmax, lmin = math.log(a0), math.log(a_end)
    rows, cols = (torch.tensor(v, dtype=torch.long) for v in zip(*free)) if free else (torch.zeros(0, dtype=torch.long),) * 2

    def tab(th):
        w = th[:n]
        sig = torch.cat([th.new_full((1,), lmax), lmax + torch.cumsum(torch.softmax(w, 0), 0) * (lmin - lmax)]).exp()
        Cm = th.new_zeros(n, n).index_put((rows.to(th.device), cols.to(th.device)), th[n:])
        out = [th.new_zeros(n)]
        for i in range(n):
            wts = torch.cat([Cm[i, :i], (1 - Cm[i, :i].sum()).view(1), th.new_zeros(n - i - 1)])
            r = sig[i + 1] / sig[i]
            out.append(r * out[i] + (1 - r) * wts)
        return torch.cat([th.new_full((1,), a0), sig[1:]]), torch.stack(out), torch.cat([th.new_full((1,), a0), sig[1:n]])

    theta = torch.cat([torch.as_tensor(np.log(np.asarray(dt, np.float64))), torch.as_tensor(np.array([C[k, j] for k, j in free]))])
    names = [f"w_{k}" for k in range(n)] + [f"C[{k},{j}]" for k, j in free]
    return Coordinates(name, theta, names, tab, a0)


def _structure():
    """results/experiments/edm2_img512/structure/scripts/structure.py (GS adapters of the structure study), imported lazily."""
    d = str(ROOT / "results" / "experiments" / "edm2_img512" / "structure" / "scripts")
    if d not in sys.path:
        sys.path.insert(0, d)
    import structure  # noqa: E402

    return structure


class _Recorder:
    """structure.Recorder with the recorded inputs and levels kept in the autograd graph."""

    def __init__(self):
        self.inputs, self.taus = [], []

    def __call__(self, x, sigma, labels=None):
        self.inputs.append(x.double().flatten())
        self.taus.append(torch.as_tensor(sigma).double().flatten()[0])
        e = torch.zeros_like(x)
        e.view(-1)[len(self.inputs)] = 1.0
        return e


def gs_coords(backbone, raw: list | None = None, tab: tuple | None = None, n: int | None = None, name: str = "A2_gs_official") -> Coordinates:
    """Structure arms A2 / A2o: the official GSWrapper raw parameters (gs.parameters() order: mu_logit, t_couple, c_i_diff,
    a_i_diff), input feed alpha(t'_0) 80 z. The point is raw (a control's raw_params) or the official GS parameters of a
    tableau tab = (a, B, tau) (structure.gs_from_tableau, exact per-step min-norm solve). The map to p runs the official
    sampler on coefficient vectors (structure.ArmGS.tableau) with GS's own parameters in fp64; J_T and d2T by autograd.
    The GS parameterization is redundant (dead and redundant raw parameters): structural null space of J_T."""
    st = _structure()
    ge = st.ce.ge
    ctx = dict(net=backbone.net, gnet=backbone.guide, w=backbone.guidance)
    if tab is not None:
        arm, solve_err = st.gs_from_tableau(ctx, *(np.asarray(v, np.float64) for v in tab))
    else:
        arm, solve_err = st.ArmGS(ge.build(ctx, n, "GS"), True), None
    gs, params = arm.gs, arm.params
    for prm in params:
        prm.data = prm.data.double()
    if raw is not None:
        with torch.no_grad():
            for prm, v in zip(params, raw, strict=True):
                prm.copy_(torch.as_tensor(np.asarray(v, np.float64)).view(prm.shape))
    sizes = [prm.numel() for prm in params]
    pnames = [f"{k}[{i}]" for k, prm in zip(_gs_param_names(gs, params), params) for i in range(prm.numel())]

    def put(theta):
        with torch.no_grad():
            for prm, v in zip(params, theta.to(params[0].device).split(sizes)):
                prm.copy_(v.view(prm.shape))

    def extract() -> torch.Tensor:
        rec, orig, ck = _Recorder(), gs.model.model, ge.cp.checkpoint
        e0 = torch.zeros(1, arm.n + 1, 1, 1, dtype=torch.float64, device=params[0].device)
        e0[0, 0] = 1.0
        gs.model.model, ge.cp.checkpoint = rec, (lambda f, *args, use_reentrant=False, **kw: f(*args, **kw))
        try:
            out = gs.student_sampler_fn(e0 * arm.feed().double(), condition=None)[0].double().flatten()
        finally:
            gs.model.model, ge.cp.checkpoint = orig, ck
        U = torch.stack(rec.inputs[:arm.n])
        a = torch.cat([U[:, 0], out[:1]])
        B = torch.cat([U[:, 1:], out[None, 1:]])
        return to_p(a, B, torch.stack(rec.taus[:arm.n]))

    def p_of(theta):
        put(theta)
        with torch.no_grad():
            return extract().cpu()

    def derivatives(theta, second=True):
        put(theta)
        for prm in params:
            prm.requires_grad_(True)
        with torch.enable_grad():
            pv = extract()
            rows, T2 = [], torch.zeros(len(pv), len(theta), len(theta), dtype=torch.float64)
            for m in range(len(pv)):
                gm = torch.autograd.grad(pv[m], params, retain_graph=True, create_graph=second, allow_unused=True)
                gm = torch.cat([(torch.zeros_like(prm) if x is None else x).flatten() for x, prm in zip(gm, params)])
                rows.append(gm.detach().cpu())
                for i in range(len(theta) if second else 0):
                    if gm[i].requires_grad:
                        hi = torch.autograd.grad(gm[i], params, retain_graph=True, allow_unused=True)
                        T2[m, i] = torch.cat([(torch.zeros_like(prm) if x is None else x).flatten() for x, prm in zip(hi, params)]).cpu()
        for prm in params:
            prm.requires_grad_(True)
        return torch.stack(rows), T2

    theta = torch.cat([prm.detach().flatten().cpu() for prm in params])
    if tab is not None:  # the solve wrote fp32 parameters: Gauss-Newton in fp64 onto the tableau (min-norm steps)
        target = to_p(*(torch.as_tensor(np.asarray(v, np.float64)) for v in tab))
        for _ in range(4):
            Jt = derivatives(theta, second=False)[0]
            theta = theta - torch.linalg.pinv(Jt, rtol=1e-10) @ (p_of(theta) - target)
        solve_err = dict(solve=solve_err, refined_p_max_abs=float((p_of(theta) - target).abs().max()))
    c = Coordinates(name, theta, pnames, lambda th: from_p(p_of(th), arm.n, float(st.SMAX)), float(st.SMAX), derivatives=derivatives)
    c.gs_solve_err = solve_err
    return c


def _gs_param_names(gs, params) -> list[str]:
    ids = {id(prm): k for k, prm in gs.named_parameters()}
    return [ids.get(id(prm), "param") for prm in params]


def fd_derivatives(p_of: Callable, h1: float = 1e-6, h2: float = 1e-4) -> Callable:
    """(J_T, d2T) of a cheap non-autograd map by central differences in fp64 (the official GS sampler)."""
    def derivs(theta):
        P = len(theta)
        e = torch.eye(P, dtype=torch.float64)
        J = torch.stack([(p_of(theta + h1 * e[i]) - p_of(theta - h1 * e[i])) / (2 * h1) for i in range(P)], 1)
        p0 = p_of(theta)
        T2 = torch.zeros(len(p0), P, P, dtype=torch.float64)
        for i in range(P):
            T2[:, i, i] = (p_of(theta + h2 * e[i]) - 2 * p0 + p_of(theta - h2 * e[i])) / h2 ** 2
            for j in range(i):
                d = (p_of(theta + h2 * (e[i] + e[j])) - p_of(theta + h2 * (e[i] - e[j])) - p_of(theta - h2 * (e[i] - e[j]))
                     + p_of(theta - h2 * (e[i] + e[j]))) / (4 * h2 ** 2)
                T2[:, i, j] = T2[:, j, i] = d
        return J, T2
    return derivs


def ddim_tableau(grid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, B = tableau.ddim(np.asarray(grid, np.float64))
    return a, B, a[:-1].copy()


def own_coords(saved: dict, backbone=None) -> Coordinates:
    """The coordinates a control was trained in, from its JSON:
    - control_spaces S2 JSON ("space"), tableau JSONs (a, B[, tau]): S2_full_history (structure arm A4no2, FINAL A/B);
      arm A4all or fixed_endpoint: S2 with a_N fixed; arm A3: tableau_coords; arm A2 / A2o: gs_coords (raw_params);
    - oc_edm2 JSONs (dt, C, sigmas): family full = structure arm A1 (as_full_*), else ours3 = S1 + fixed_endpoint."""
    if "space" in saved:
        assert saved["space"] == "S2_full_history", "own coordinates implemented for S2 space controls (S1 / S3 / S4: add a map)"
        import control_spaces

        point = control_spaces.restore(saved, torch.float64)
        a, B = point.denoiser().a, point.denoiser().B
        end = saved["constants"].get("fixed_endpoint")
        return s2_coords(a.detach().numpy(), B.detach().numpy(), end, "S2_full_history" + ("_fixed_endpoint" if end else ""))
    if "dt" in saved and "C" in saved:
        assert saved.get("xi") is None, "evaluation offsets xi: not grid_coupled"
        assert abs(saved["sigmas"][0] - 80.0) < 1e-3, "oc_edm2 family with a0 = 80"
        full = saved.get("family") == "full"
        n = len(saved["dt"])
        mask = None if full else [[1 if 0 < k - j <= 2 else 0 for j in range(n)] for k in range(n)]
        return softmax_history_coords(saved["dt"], saved["C"], 80.0, 0.002, mask, "A1_softmax_full_history" if full else "S1_restricted_history_fixed_endpoint")
    a, B = np.asarray(saved["a"], np.float64), np.asarray(saved["B"], np.float64)
    n = B.shape[1]
    tau = np.asarray(saved.get("tau", saved.get("s", a[:n])), np.float64)
    arm = saved.get("arm")
    if arm in ("A2", "A2o"):
        return gs_coords(backbone, raw=saved["raw_params"], n=n, name=f"{arm}_gs_official")
    if arm == "A3":
        return tableau_coords(a, B, tau, "A3_gs_tableau")
    assert np.allclose(tau, a[:n], rtol=1e-6, atol=0), "own evaluation levels: not grid_coupled (use arm A3 coordinates)"
    if arm == "A4all" or saved.get("fixed_endpoint") is True or saved.get("constraints") == [1, 2, 3]:
        return s2_coords(a, B, float(a[-1]), "A4all_S2_fixed_endpoint" if arm == "A4all" else "S2_full_history_fixed_endpoint")
    return s2_coords(a, B, None, "S2_full_history" if arm in (None, "A4no2") else f"{arm}_S2_full_history")


def coords_at(kind: str, a, B, s, backbone=None) -> Coordinates:
    """Another coordinate system at the same tableau point: A3 (tableau_coords), S2 (needs s = a[:N]), A2 (official GS)."""
    a, B, s = (np.asarray(v.detach().cpu() if torch.is_tensor(v) else v, np.float64) for v in (a, B, s))
    if kind == "A3":
        return tableau_coords(a, B, s, "A3_gs_tableau")
    if kind == "S2":
        assert np.allclose(s, a[:-1], rtol=1e-9, atol=0), "point is not grid_coupled"
        assert np.allclose(B.sum(1)[1:], 1 - a[1:] / a[0], atol=1e-9), "point violates constant_velocity_exactness"
        return s2_coords(a, B)
    if kind == "A2":
        return gs_coords(backbone, tab=(a, B, s), name="A2_gs_official")
    raise ValueError(kind)


def euler_coords(c: Coordinates, backbone) -> Coordinates | None:
    """The training start (DDIM / Euler on backbone.grid) in the coordinates of c (None if unknown)."""
    n = c.n
    a, B, s = ddim_tableau(backbone.grid(n))
    if c.name.startswith("A1_") or c.name.startswith("S1_"):
        h = -np.diff(np.log(a))
        return softmax_history_coords(h / h.sum(), np.zeros((n, n)), a[0], a[-1], None if c.name.startswith("A1_") else
                                      [[1 if 0 < k - j <= 2 else 0 for j in range(n)] for k in range(n)], c.name)
    if c.name.startswith("A3"):
        return tableau_coords(a, B, s, c.name)
    if c.name.startswith("A2"):
        return gs_coords(backbone, tab=(a, B, s), name=c.name)
    if "fixed_endpoint" in c.name:
        end = float(c.tab(c.theta)[0][-1])
        a, B, s = ddim_tableau(np.concatenate([backbone.grid(n)[:-1], [end]]))
        return s2_coords(a, B, end, c.name)
    return s2_coords(a, B, None, c.name)


# ---- objective -----------------------------------------------------------------------------------------------------------

def _for(f: Callable, primal, tangent, cot, cot_tangent):
    """Forward-over-reverse at one stage: (f(x), df, vjp_f(cot), d vjp_f(cot)) along (tangent, cot_tangent)."""
    def both(x, c):
        out, fn = vjp(f, x)
        return out, fn(c)[0]
    (out, gx), (dout, dgx) = jvp(both, (primal, cot), (tangent, cot_tangent))
    return out, dout, gx, dgx


class Objective:
    """J(p) on a fixed split (module doc). n: first n noises (None = all); chunk: samples per network pass."""

    def __init__(self, backbone, n_steps: int, a0: float, cost: str = "train", split: str = "val", n: int | None = 256,
                 clamp: bool = True, chunk: int | None = None, device=None):
        self.bb, self.N, self.a0, self.clamp, self.cost = backbone, n_steps, float(a0), clamp, cost
        self.device = device or backbone.device
        data = backbone.split(split)
        self.z = data["noise"][:n].to(self.device)
        self.y = None if data["label"] is None else data["label"][:n].to(self.device)
        self.points = cost == "points" or type(backbone).__name__ == "Toy2D"
        if self.points:
            self.bandwidths = obj.PointCost.bandwidths
            self.bank = torch.load(backbone.data / "bank.pt", map_location=self.device).double()
            with torch.no_grad():
                m = len(self.bank)
                self.bank_term = (point_ksum(self.bank, self.bank, self.bandwidths) - m * len(self.bandwidths)) / (m * (m - 1))
        elif cost == "cls":
            self.features = ClsFeatures(self.device)
            self.bank = torch.load(EDM2_REFS / "bank.pt", map_location=self.device)["feats"].double()
        else:
            self.features = obj.Features(self.device)
            self.bank = torch.load(backbone.data / "bank.pt", map_location=self.device).double()
        self.chunk = chunk or (len(self.z) if self.points else 1 if type(backbone).__name__ == "Edm2" else 4)
        self.slices = [slice(i, min(i + self.chunk, len(self.z))) for i in range(0, len(self.z), self.chunk)]
        self.dtype = torch.float64 if self.z.dtype == torch.float64 else torch.float32

    # pieces
    def rollout(self, p: torch.Tensor, sl: slice) -> torch.Tensor:
        a, B, s = from_p(p, self.N, self.a0)
        y = None if self.y is None else self.y[sl]
        return self.bb.sample_from(tableau.rollout(lambda u, lev: self.bb.denoise(u, lev, y), self.z[sl], a, B, False, s), a[-1])

    def phi(self, x: torch.Tensor) -> torch.Tensor:
        return x.flatten(1) if self.points else self.features(images(self.bb, x, self.clamp))

    def mmd(self, f: torch.Tensor) -> torch.Tensor:
        return point_mmd(f, self.bank, self.bandwidths, self.bank_term) if self.points else obj.mmd2(f, self.bank)

    @torch.no_grad()
    def all_features(self, p: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.phi(self.rollout(p, sl)) for sl in self.slices]).double()

    def value(self, p: torch.Tensor) -> float:
        with torch.no_grad():
            return float(self.mmd(self.all_features(p)))

    def costate(self, Phi: torch.Tensor) -> tuple[float, torch.Tensor]:
        f = Phi.detach().double().requires_grad_()
        with torch.enable_grad():
            J = self.mmd(f)
            return float(J.detach()), torch.autograd.grad(J, f)[0]

    def kernel_hvp(self, Phi: torch.Tensor, dPhi: torch.Tensor) -> torch.Tensor:
        """(d^2 MMD / dphi^2) dPhi, fp64."""
        f = Phi.detach().double().requires_grad_()
        with torch.enable_grad():
            g = torch.autograd.grad(self.mmd(f), f, create_graph=True)[0]
            return torch.autograd.grad(g, f, dPhi.double())[0]

    def _lam(self, lam: torch.Tensor, sl: slice) -> torch.Tensor:
        return lam[sl].to(self.dtype)

    # first order
    def gradient(self, p: torch.Tensor) -> tuple[float, torch.Tensor, torch.Tensor]:
        """(J, dJ/dp, features) by reverse mode, staged per chunk."""
        Phi = self.all_features(p)
        J, lam = self.costate(Phi)
        g = torch.zeros_like(p)
        for sl in self.slices:
            with torch.no_grad():
                x = self.rollout(p, sl)
            mu = vjp(self.phi, x)[1](self._lam(lam, sl))[0]
            g += vjp(lambda q: self.rollout(q, sl), p)[1](mu)[0]
        return J, g, Phi

    # second order
    def hessian(self, p: torch.Tensor, Q: torch.Tensor, log=None, method: str = "double_backward") -> dict:
        """Q^T H_p Q (= G + S) and S Q for the columns of Q [P_p, r]. method double_backward (default): per sample one
        graph of g_c = vjp(lam_c) with create_graph, then r reverse passes through it, d(g_c . q)/d(p, lam_c) = (S_c q,
        J_c q); forward_over_reverse: one staged torch.func pass per column (same quantities; ~5x slower on EDM2)."""
        Phi = self.all_features(p)
        J, lam = self.costate(Phi)
        r = Q.shape[1]
        SQ = torch.zeros(len(p), r, dtype=torch.float64, device=p.device)
        dPhi = torch.zeros(r, *Phi.shape, dtype=torch.float64, device=p.device)
        grads = []
        if method == "double_backward":
            g = torch.zeros_like(p)
            with torch.enable_grad():
                for i, sl in enumerate(self.slices):
                    pl = p.detach().clone().requires_grad_()
                    lc = self._lam(lam, sl).clone().requires_grad_()
                    gc = torch.autograd.grad(self.phi(self.rollout(pl, sl)), pl, lc, create_graph=True)[0]
                    for j in range(r):
                        a, b = torch.autograd.grad(gc @ Q[:, j], [pl, lc], retain_graph=j < r - 1)
                        SQ[:, j] += a
                        dPhi[j, sl] = b.double()
                    g += gc.detach()
                    del gc
                    if log and (i + 1) % max(1, len(self.slices) // 8) == 0:
                        log(f"hessian chunk {i + 1}/{len(self.slices)}")
            grads = [g]
        for j in range(r if method == "forward_over_reverse" else 0):
            q, gj = Q[:, j], torch.zeros_like(p)
            for sl in self.slices:
                x, dx = jvp(lambda t: self.rollout(t, sl), (p,), (q,))
                lc = self._lam(lam, sl)
                _, dphi, mu, dmu = _for(self.phi, x, dx, lc, torch.zeros_like(lc))
                _, _, gc, sq = _for(lambda t: self.rollout(t, sl), p, q, mu, dmu)
                SQ[:, j] += sq
                gj += gc
                dPhi[j, sl] = dphi.double()
            grads.append(gj)
            if log:
                log(f"hessian column {j + 1}/{r}")
        KdPhi = torch.stack([self.kernel_hvp(Phi, dPhi[j]) for j in range(r)])
        G = torch.einsum("imd,jmd->ij", dPhi, KdPhi)
        S = Q.T @ SQ
        g = torch.stack(grads)
        return dict(J=J, g=g[0], g_passes_max_abs_diff=float((g - g[0]).abs().max()), G=G, S=S, SQ=SQ, Phi=Phi, dPhi_norms=dPhi.flatten(1).norm(dim=1),
                    method=method)

    def hvp(self, p: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(g, H v) exact forward-over-reverse, the full batch-coupled product (two sweeps)."""
        Phi = self.all_features(p)
        _, lam = self.costate(Phi)
        dPhi = torch.zeros_like(Phi)
        for sl in self.slices:
            x, dx = jvp(lambda t: self.rollout(t, sl), (p,), (v,))
            dPhi[sl] = jvp(self.phi, (x,), (dx,))[1].double()
        dlam = self.kernel_hvp(Phi, dPhi)
        g, hv = torch.zeros_like(p), torch.zeros_like(p)
        for sl in self.slices:
            x, dx = jvp(lambda t: self.rollout(t, sl), (p,), (v,))
            _, _, mu, dmu = _for(self.phi, x, dx, self._lam(lam, sl), self._lam(dlam, sl))
            _, _, gc, hc = _for(lambda t: self.rollout(t, sl), p, v, mu, dmu)
            g += gc
            hv += hc
        return g, hv

    def hvp_double_backward(self, p: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(g, H v) by autograd double backward through the un-staged per-chunk graph (E4's reference method)."""
        Phi = self.all_features(p)
        _, lam = self.costate(Phi)
        sv, Jv, g = torch.zeros_like(p), torch.zeros_like(Phi), torch.zeros_like(p)
        with torch.enable_grad():
            for sl in self.slices:
                pl = p.detach().clone().requires_grad_()
                lc = self._lam(lam, sl).clone().requires_grad_()
                gc = torch.autograd.grad(self.phi(self.rollout(pl, sl)), pl, lc, create_graph=True)[0]
                a, b = torch.autograd.grad(gc @ v, [pl, lc])
                sv += a
                Jv[sl] = b.double()
                g += gc.detach()
            dlam = self.kernel_hvp(Phi, Jv)
            for sl in self.slices:
                pl = p.detach().clone().requires_grad_()
                sv += torch.autograd.grad(self.phi(self.rollout(pl, sl)), pl, self._lam(dlam, sl))[0]
        return g, sv

    def fd_hvp(self, p: torch.Tensor, v: torch.Tensor, h: float) -> torch.Tensor:
        return (self.gradient(p + h * v)[1] - self.gradient(p - h * v)[1]) / (2 * h)

    @torch.no_grad()
    def value_latents(self, p: torch.Tensor, batch: int = 16) -> tuple[float, torch.Tensor]:
        """(J, final samples) with forward batches of `batch` samples (scaled_curvature: faster than the chunked value())."""
        x = torch.cat([self.rollout(p, slice(i, i + batch)) for i in range(0, len(self.z), batch)])
        f = torch.cat([self.phi(x[i:i + batch]) for i in range(0, len(x), batch)]).double()
        return float(self.mmd(f)), x

    @torch.no_grad()
    def pixel_stats(self, p: torch.Tensor) -> dict:
        """Fraction of clamp-free decoded pixels at or beyond the clamp bounds (<= 0 or >= 1)."""
        lo = hi = tot = 0
        for sl in self.slices:
            im = images(self.bb, self.rollout(p, sl), clamp=False)
            lo += int((im <= 0).sum())
            hi += int((im >= 1).sum())
            tot += im.numel()
        return dict(frac_le0=lo / tot, frac_ge1=hi / tot, frac_at_or_beyond=(lo + hi) / tot, pixels=tot)


# ---- assembly in own coordinates ----------------------------------------------------------------------------------------

def range_basis(mats: list[torch.Tensor], tol: float = 1e-8) -> torch.Tensor:
    """Orthonormal basis of the union of the column spaces (relative singular-value tolerance tol)."""
    A = torch.cat([m / m.norm().clamp_min(1e-300) for m in mats], 1)
    U, s, _ = torch.linalg.svd(A, full_matrices=False)
    return U[:, s > tol * s.max()]


def own_hessian(coords: Coordinates, Q: torch.Tensor, M: torch.Tensor, g_p: torch.Tensor, derivs: tuple | None = None) -> dict:
    """H_theta = J_T^T H_p J_T + sum_m g_p[m] d2T_m from M = Q^T H_p Q (symmetrised), range(J_T) within range(Q).
    derivs: precomputed coords.jac_hess()."""
    JT, T2 = (t.to(Q) for t in (derivs or coords.jac_hess()))
    R = Q.T @ JT
    lost = float((JT - Q @ R).norm() / JT.norm().clamp_min(1e-300))
    H = R.T @ M @ R + torch.einsum("m,mij->ij", g_p, T2)
    return dict(H=(H + H.T) / 2, g=JT.T @ g_p, JT=JT, range_residual=lost)


def _orth(A: np.ndarray, tol: float) -> np.ndarray:
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    return U[:, s > tol * s.max()] if s.size and s.max() > 0 else U[:, :0]


def _loadings(vec: np.ndarray, names: list[str], k: int = 4) -> dict:
    idx = np.argsort(-np.abs(vec))[:k]
    return {names[i]: round(float(vec[i]), 4) for i in idx}


def _cond(ev: np.ndarray) -> float:
    a = np.abs(ev)
    return float(a.max() / a.min()) if a.size and a.min() > 0 else float("inf")


def analyze(H: np.ndarray, g: np.ndarray, JT: np.ndarray, names: list[str], J0: float, tol_null: float = 1e-8,
            g_euler: np.ndarray | None = None, k_dirs: int = 3) -> dict:
    """Spectral summary in own coordinates (module doc). Effective subspace = row space of J_T (structural null removed)."""
    P = len(g)
    R = _orth(JT.T, tol_null)
    null_dim = P - R.shape[1]
    He = R.T @ H @ R
    ev, U = np.linalg.eigh(He)
    V = R @ U
    scale = np.max(np.abs(ev)) if ev.size else 0.0
    d = np.abs(np.diag(H)).copy()
    dead = d <= 1e-14 * max(d.max(), 1e-300)
    d[dead] = 1.0
    Dm = 1 / np.sqrt(d)
    Rj = _orth((Dm[:, None] * JT.T), tol_null)
    Hj = (Dm[:, None] * H * Dm[None, :])
    evj = np.linalg.eigvalsh(Rj.T @ Hj @ Rj)
    ge = R.T @ g
    newton_e = -np.linalg.solve(He, ge) if ev.size and np.all(ev != 0) else np.full(len(ge), np.nan)
    step = R @ newton_e
    pred = -(ge @ newton_e + 0.5 * newton_e @ He @ newton_e)
    order = np.argsort(-np.abs(ev))
    out = dict(
        P=P, structural_null_dim=int(null_dim), effective_dim=int(R.shape[1]), J=J0,
        grad_norm=float(np.linalg.norm(g)), grad_norm_effective=float(np.linalg.norm(ge)), grad_rel_J=float(np.linalg.norm(g) / abs(J0)),
        grad_rel_euler=float(np.linalg.norm(g) / np.linalg.norm(g_euler)) if g_euler is not None else None,
        eigenvalues=ev.tolist(), inertia=dict(positive=int((ev > 0).sum()), negative=int((ev < 0).sum()), zero=int((ev == 0).sum())),
        min_eig_rel=float(ev.min() / scale) if scale else None,
        cond_raw=_cond(ev), cond_jacobi=_cond(evj), eigenvalues_jacobi=evj.tolist(), jacobi_dead_coordinates=[names[i] for i in np.flatnonzero(dead)],
        newton=dict(step=dict(zip(names, step.tolist())), length=float(np.linalg.norm(step)), max_abs=float(np.abs(step).max()) if step.size else 0.0,
                    predicted_decrease=float(pred), predicted_decrease_rel_J=float(pred / abs(J0)), valid=bool(ev.size and ev.min() > 0)),
        stiff=[dict(eig=float(ev[i]), loadings=_loadings(V[:, i], names)) for i in order[:k_dirs]],
        sloppy=[dict(eig=float(ev[i]), loadings=_loadings(V[:, i], names)) for i in order[::-1][:k_dirs]],
        negative=[dict(eig=float(ev[i]), loadings=_loadings(V[:, i], names)) for i in np.flatnonzero(ev < 0)],
        diag=dict(zip(names, np.diag(H).tolist())),
    )
    return out, V, ev


def step_sizes(lam: float, J0: float, rel=(1e-3, 1e-2, 1e-1), lo: float = 1e-3, hi: float = 0.3) -> list[float]:
    """Steps where the quadratic term is a fraction rel of J0, clipped to [lo, hi] (coordinate units)."""
    return [float(np.clip(math.sqrt(2 * r * abs(J0) / max(abs(lam), 1e-300)), lo, hi)) for r in rel]


def quadratic_check(objective: Objective, coords: Coordinates, H: np.ndarray, g: np.ndarray, J0: float, vecs: dict, rel=(1e-3, 1e-2, 1e-1)) -> list[dict]:
    """J(theta +- t v) - J0 against the model +-t g.v + t^2/2 v'Hv for named unit vectors v (3 step sizes each)."""
    out = []
    th = coords.theta.to(objective.device)
    for name, v in vecs.items():
        v = v / np.linalg.norm(v)
        gv, vHv = float(g @ v), float(v @ H @ v)
        for t in step_sizes(vHv, J0, rel):
            vt = torch.as_tensor(t * v, device=objective.device)
            jp, jm = (objective.value(coords.p(th + s * vt).to(objective.device)) - J0 for s in (1, -1))
            out.append(dict(direction=name, t=t, vHv=vHv, gv=gv, actual_plus=jp, actual_minus=jm, model_plus=t * gv + 0.5 * t * t * vHv,
                            model_minus=-t * gv + 0.5 * t * t * vHv, curvature_fd=(jp + jm) / (t * t), curvature_rel_err=((jp + jm) / (t * t) - vHv) / abs(vHv)))
    return out


# ---- curvature at a stated scale ----------------------------------------------------------------------------------------

def sym_design(U: np.ndarray) -> np.ndarray:
    """Rows u'Au as linear functions of the upper-triangle entries of a symmetric A (off-diagonal weight 2)."""
    d = U.shape[1]
    iu = np.triu_indices(d)
    return U[:, iu[0]] * U[:, iu[1]] * np.where(iu[0] == iu[1], 1.0, 2.0)


def sym_from(a: np.ndarray, d: int) -> np.ndarray:
    A = np.zeros((d, d))
    A[np.triu_indices(d)] = a
    return A + np.triu(A, 1).T


def scaled_curvature(objective: Objective, coords: Coordinates, r: float, basis: np.ndarray | None = None, oversample: float = 2.0,
                     seed: int = 0, batch: int = 16, bootstrap: int = 200, log=None) -> dict:
    """Quadratic model of J over the sphere of radius r around theta* in the coordinates of `coords` (own coordinates).

    Sampling: K = ceil(oversample * d (d + 1) / 2) directions u_k uniform on the unit sphere of the d-dim subspace spanned
    by the orthonormal columns of basis (default: all coordinates; for redundant coordinates pass the effective subspace),
    antithetic pairs: J at theta* +- r B u_k (2K + 1 evaluations, the deterministic val objective). Fit (least squares):
      even part e_k = (J+ + J- - 2 J0) / r^2 = u_k' A u_k   -> A (scaled curvature, d (d + 1) / 2 unknowns),
      odd part  o_k = (J+ - J-) / (2 r)       = u_k' b      -> b (scaled slope).
    A is the curvature averaged over the sphere at scale r (for a smooth J, A = H + O(r^2)); quartic terms and non-smooth
    structure (clamp kinks) appear as fit residuals. Returns A and b in theta coordinates (B A B', B b), relative residuals,
    bootstrap (over directions) spread of the eigenvalues, and the RMS change of the final samples at radius r."""
    th = coords.theta.to(objective.device)
    P = len(th)
    Bm = np.eye(P) if basis is None else np.asarray(basis, np.float64)
    d = Bm.shape[1]
    K = int(math.ceil(oversample * d * (d + 1) / 2))
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((K, d))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    J0, x0 = objective.value_latents(coords.p(th).to(objective.device), batch)
    Jp, Jm, rms = np.zeros(K), np.zeros(K), np.zeros(K)
    Bt = torch.as_tensor(Bm, device=objective.device)
    for k in range(K):
        step = r * (Bt @ torch.as_tensor(U[k], device=objective.device))
        Jp[k], xp = objective.value_latents(coords.p(th + step).to(objective.device), batch)
        Jm[k], xm = objective.value_latents(coords.p(th - step).to(objective.device), batch)
        rms[k] = 0.5 * (float((xp - x0).double().square().mean().sqrt()) + float((xm - x0).double().square().mean().sqrt()))
        if log and (k + 1) % max(1, K // 10) == 0:
            log(f"scaled curvature r={r:g}: {k + 1}/{K} directions")
    e, o = (Jp + Jm - 2 * J0) / r ** 2, (Jp - Jm) / (2 * r)
    D = sym_design(U)
    a = np.linalg.lstsq(D, e, rcond=None)[0]
    b = np.linalg.lstsq(U, o, rcond=None)[0]
    A = sym_from(a, d)
    boot = []
    for _ in range(bootstrap):
        idx = rng.integers(0, K, K)
        boot.append(np.linalg.eigvalsh(sym_from(np.linalg.lstsq(D[idx], e[idx], rcond=None)[0], d)))
    boot = np.array(boot)
    return dict(r=r, d=d, K=K, evaluations=2 * K + 1, J0=J0, A=A.tolist(), b=b.tolist(), H=(Bm @ A @ Bm.T).tolist(), g=(Bm @ b).tolist(),
                even_residual_rel=float(np.linalg.norm(e - D @ a) / np.linalg.norm(e)), odd_residual_rel=float(np.linalg.norm(o - U @ b) / np.linalg.norm(o)),
                design_cond=float(np.linalg.cond(D)), eig=np.linalg.eigvalsh(A).tolist(), eig_boot_q05=np.quantile(boot, 0.05, 0).tolist(),
                eig_boot_q95=np.quantile(boot, 0.95, 0).tolist(), rms_sample_change=dict(mean=float(rms.mean()), min=float(rms.min()), max=float(rms.max())),
                J_plus=Jp.tolist(), J_minus=Jm.tolist(), U=U.tolist(), seed=seed)
