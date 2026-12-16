"""velocity_form: the canonical causal update of every few-step sampler, its conversions and the named constraints.

    x_{k+1} = alpha_k x_0 + sum_{j <= k} W[k, j] v_j,   v_j = v_theta(x_j, t_j),   k = 0..N-1.

x_k is the state at flow time t_k (t = 0 noise, t = 1 data) and x_0 = (1 - t_0) z for unit noise z. The velocity comes
from the backbone's VE denoiser D (backbones.py): sigma = (1 - t) / t, u = x / t, v = (D(u, sigma) - x) / (1 - t); for
flow backbones this is the network's own velocity, for diffusion backbones it is a definition. The sample is
backbone.sample_from(x_N / t_N, sigma(t_N)), the denoiser_form's sample_from(u_N, a_N).

Independent evaluation coordinates (learned baselines with their own level s): stage j evaluates the velocity at time
tau_j of the point u_j = x_j / t_j, so the network sees y_j = tau_j u_j and v_j = (D(u_j, sigma(tau_j)) - y_j) / (1 - tau_j).
grid_coupling is tau = t[:N] (stored as tau = None).

denoiser_form (tableau.py): u_k = a_k z + sum_{j<k} B[k, j] D_j, D_j = D(u_j, s_j) (s = a[:N] by default), sample
sample_from(u_N, end) (end = a_N by default). Both forms are linear in the noise and the past network outputs and call the
network at the same points, so the conversions are exact linear maps, traced here on basis vectors in float64 and
differentiable in the controls. docs/control_spaces_math.md has the derivations.
"""
from dataclasses import dataclass
from typing import Callable

import torch
from torch.utils.checkpoint import checkpoint


def level(t: torch.Tensor) -> torch.Tensor:
    """Noise level sigma of flow time t."""
    return (1 - t) / t


def flow_time(sigma: torch.Tensor) -> torch.Tensor:
    """Flow time t of noise level sigma."""
    return 1 / (1 + sigma)


@dataclass
class VelocityForm:
    """alpha [N], W [N, N] lower triangular, t [N + 1] state grid, tau [N] evaluation times (None: grid_coupling)."""

    alpha: torch.Tensor
    W: torch.Tensor
    t: torch.Tensor
    tau: torch.Tensor | None = None

    @property
    def n(self) -> int:
        return self.W.shape[0]

    def to(self, dtype: torch.dtype | None = None, device=None) -> "VelocityForm":
        cast = lambda v: None if v is None else v.to(dtype=dtype or v.dtype, device=device or v.device)
        return VelocityForm(cast(self.alpha), cast(self.W), cast(self.t), cast(self.tau))

    def evaluation(self) -> torch.Tensor:
        """Evaluation times of the N stages."""
        return self.t[:-1] if self.tau is None else self.tau


@dataclass
class DenoiserForm:
    """a [N + 1] noise coefficients, B [N + 1, N], s [N] evaluation levels (None: a[:N]), end sample level (None: a[N])."""

    a: torch.Tensor
    B: torch.Tensor
    s: torch.Tensor | None = None
    end: torch.Tensor | None = None


def denoiser_to_velocity(a: torch.Tensor, B: torch.Tensor, s: torch.Tensor | None = None, end: torch.Tensor | None = None,
                         t: torch.Tensor | None = None) -> VelocityForm:
    """Exact velocity_form of a denoiser_form tableau.

    The state grid is t_k = flow_time(a_k) (t_N = flow_time(end) when end is given), or t when given (any positive grid
    with t_0 = flow_time(a_0): a different but equivalent coordinate for the states of a tableau with s). x_k = t_k u_k.
    """
    dtype, f64 = a.dtype, torch.float64
    a, B = a.to(f64), B.to(f64)
    n = B.shape[1]
    if t is None:
        t = flow_time(a)
        if end is not None:
            t = torch.cat([t[:-1], flow_time(torch.as_tensor(end, dtype=f64, device=a.device).reshape(1))])
    t = t.to(f64)
    tau = None if s is None else flow_time(s.to(f64))
    ev = t[:-1] if tau is None else tau
    eye = torch.eye(n + 1, dtype=f64, device=a.device)  # basis [z, v_0 .. v_{N-1}]
    rows, outs = [], []
    for k in range(n + 1):
        u = a[k] * eye[0]
        for j, d in enumerate(outs):
            u = u + B[k, j] * d
        rows.append(t[k] * u)
        if k < n:
            outs.append(ev[k] * u + (1 - ev[k]) * eye[k + 1])  # D_k = tau_k u_k + (1 - tau_k) v_k
    X = torch.stack(rows[1:])
    alpha, W = X[:, 0] / (1 - t[0]), X[:, 1:]
    return VelocityForm(alpha.to(dtype), W.to(dtype), t.to(dtype), None if tau is None else tau.to(dtype))


def velocity_to_denoiser(vf: VelocityForm) -> DenoiserForm:
    """Exact denoiser_form (a, B, s, end) of a velocity_form; s and end are always explicit.

    a_k is the noise coefficient of u_k = x_k / t_k. In S1 / S2 (constant_velocity_exactness with grid_coupling) a = sigma(t),
    s = a[:N] and end = a_N up to round-off; elsewhere the noise coefficient and the levels differ.
    """
    dtype, f64 = vf.t.dtype, torch.float64
    alpha, W, t = vf.alpha.to(f64), vf.W.to(f64), vf.t.to(f64)
    n, ev = W.shape[0], vf.evaluation().to(f64)
    eye = torch.eye(n + 1, dtype=f64, device=t.device)  # basis [z, D_0 .. D_{N-1}]
    x0 = (1 - t[0]) * eye[0]
    xs, vs = [x0], []
    for k in range(n):
        vs.append((eye[k + 1] - ev[k] / t[k] * xs[k]) / (1 - ev[k]))  # v_k = (D_k - tau_k u_k) / (1 - tau_k)
        x = alpha[k] * x0
        for j, v in enumerate(vs):
            x = x + W[k, j] * v
        xs.append(x)
    U = torch.stack([x / t[k] for k, x in enumerate(xs)])
    return DenoiserForm(U[:, 0].to(dtype), U[:, 1:].to(dtype), level(ev).to(dtype), level(t[-1]).to(dtype))


def velocity(denoise: Callable, x: torch.Tensor, t: torch.Tensor, tau: torch.Tensor | None = None, grad: bool = False) -> torch.Tensor:
    """v_theta at the state x held at grid time t, evaluated at time tau (default t) from the VE denoiser."""
    u = x / t
    ev = t if tau is None else tau
    sigma = level(ev).to(x.dtype)  # the level in the coefficients' precision (float64 from the conversions), then cast
    d = checkpoint(denoise, u, sigma, use_reentrant=False) if grad else denoise(u, sigma)
    return (d - (x if tau is None else ev * u)) / (1 - ev)


def rollout(denoise: Callable, z: torch.Tensor, vf: VelocityForm, grad: bool = False) -> torch.Tensor:
    """x_N from unit noise z; denoise(u, sigma) is the VE denoiser. With grad=True every network call is checkpointed.
    The scalar coefficients stay in vf's dtype (float64 from the conversions); the states are in z's dtype."""
    vf = vf.to(device=z.device)
    x0 = (1 - vf.t[0]) * z
    x, vs = x0, []
    for k in range(vf.n):
        vs.append(velocity(denoise, x, vf.t[k], None if vf.tau is None else vf.tau[k], grad))
        x = vf.alpha[k] * x0
        for j, v in enumerate(vs):
            x = x + vf.W[k, j] * v
    return x


def generate(backbone, vf: VelocityForm, z: torch.Tensor, y: torch.Tensor | None, grad: bool = False) -> torch.Tensor:
    """Samples of the velocity_form vf on a backbone, from unit noise z."""
    x = rollout(lambda u, sigma: backbone.denoise(u, sigma, y), z, vf, grad)
    t_end = vf.t[-1].to(z.device)
    return backbone.sample_from(x / t_end, level(t_end).to(z.dtype))


# Named constraints (directive section 2), as predicates on a velocity_form. Tolerances are absolute on O(1) quantities.

def causality(vf: VelocityForm, tol: float = 1e-6) -> bool:
    """W is lower triangular: x_{k+1} uses v_0 .. v_k only."""
    return bool(vf.W.triu(1).abs().max() <= tol) if vf.n > 1 else True


def fixed_initial_scale(vf: VelocityForm, tol: float = 1e-6) -> bool:
    """alpha_k = 1."""
    return bool((vf.alpha - 1).abs().max() <= tol)


def constant_velocity_exactness(vf: VelocityForm, tol: float = 1e-6) -> bool:
    """alpha_k = 1 and sum_j W[k, j] = t_{k+1} - t_0: exact for every constant velocity."""
    return fixed_initial_scale(vf, tol) and bool((vf.W.sum(1) - (vf.t[1:] - vf.t[0])).abs().max() <= tol)


def grid_coupling(vf: VelocityForm, tol: float = 1e-6) -> bool:
    """Network evaluation coordinates coincide with the numerical grid: tau = t[:N]."""
    return vf.tau is None or bool((vf.tau - vf.t[:-1]).abs().max() <= tol)


def fixed_endpoint(vf: VelocityForm, end: float, tol: float = 1e-6) -> bool:
    """The terminal integration coordinate is the prescribed level end (relative tolerance on sigma_N)."""
    return bool(abs(float(level(vf.t[-1].double())) / end - 1) <= tol)


def history_increments(vf: VelocityForm) -> torch.Tensor:
    """C [N, N]: step k as a DDIM step u_{k+1} = r_k u_k + (1 - r_k) sum_j C[k, j] D_j, r_k = a_{k+1} / a_k (denoiser_form)."""
    df = velocity_to_denoiser(vf.to(torch.float64))
    r = df.a[1:] / df.a[:-1]
    return (df.B[1:] - r[:, None] * df.B[:-1]) / (1 - r)[:, None]


def restricted_denoiser_history(vf: VelocityForm, tol: float = 1e-6) -> bool:
    """Each step is a DDIM step whose denoised estimate mixes the last three denoiser outputs, weights summing to 1."""
    C = history_increments(vf)
    n = C.shape[0]
    excluded = torch.ones(n, n, dtype=torch.bool, device=C.device).tril(-3)  # C[k, j] for j < k - 2
    return grid_coupling(vf, tol) and bool((C.sum(1) - 1).abs().max() <= tol) and bool((C[excluded].abs() <= tol).all())


CONSTRAINTS = dict(causality=causality, fixed_initial_scale=fixed_initial_scale, constant_velocity_exactness=constant_velocity_exactness,
                   grid_coupling=grid_coupling, restricted_denoiser_history=restricted_denoiser_history)


def constraints(vf: VelocityForm, tol: float = 1e-6) -> dict[str, bool]:
    """All endpoint-free named constraints of vf."""
    return {name: check(vf, tol) for name, check in CONSTRAINTS.items()}
