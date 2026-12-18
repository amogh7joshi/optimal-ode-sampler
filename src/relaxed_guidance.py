"""Relaxed guidance combination of the S2 sampler (free endpoint), Directive G.

Today every network call j returns one guided output D_j = s D_j^c + (1 - s) D_j^u with a single fixed s (SiT: CFG scale on
the conditional / unconditional velocity; EDM2: autoguidance weight on the main / guiding model), and the S2 tableau mixes
the D_j. Relaxed: every tableau entry gets its own conditional and unconditional weights,
    u_k = a_k z + sum_{j<k} (Bc[k, j] D_j^c + Bu[k, j] D_j^u),   k = 1..N   (u_N: the output state),
with no extra network call (D^c and D^u are the two halves of the guided call: backbone.denoise_parts).
Coordinates: S2's own (log a_1..a_N, free_B below the sub-diagonal; B = Bc + Bu keeps S2's row sums) plus E [N+1, N] on
every entry j < k:
    Bc = s B + E,   Bu = (1 - s) B - E,   so   u_k = a_k z + sum_j B[k, j] D_j + sum_j E[k, j] (D_j^c - D_j^u).
E = 0 is today's sampler (the CFG-consistent point); the CFG-consistent directions are S2's own coordinates at E = 0.
Learned guidance strength of an entry: Bc / (Bc + Bu) = s + E / B. Per-step scale of evaluation j: the direction
E[:, j] = (s_j - s) B[:, j] (stage j's output enters every later state at guidance s_j); per_step_scale() is its
least-squares fit s_j = s + sum_k E[k, j] B[k, j] / sum_k B[k, j]^2.

Rollout in velocity form (velocity_form.py), the path that trained and scores the S2 controls, so E = 0 reproduces them bit
for bit: x_{k+1} = alpha_k x_0 + sum_j W[k, j] v_j + sum_j F[k, j] dv_j with dv_j = (D_j^c - D_j^u) / (1 - t_j). (alpha, W, F)
is the exact linear image of (a, B, E) traced on basis vectors in float64 (relaxed_velocity); the first N + 1 components are
traced with the arithmetic of velocity_form.denoiser_to_velocity, and the F terms are added after the S2 sum, so at E = 0
they add exact zeros.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

import control_spaces
from velocity_form import flow_time, level

try:
    from provenance import stamp
except ImportError:  # imported without src/ on sys.path
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("provenance", Path(__file__).with_name("provenance.py"))
    _prov = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_prov)
    stamp = _prov.stamp

NAME = "S2_relaxed_guidance"
METHOD_VERSION = "s2_relaxed_guidance_v1"  # S2 free endpoint + per-entry conditional / unconditional weights
S2_METHOD_VERSION = "s2_freeendpoint_v1"  # the unrelaxed sampler (the existing S2 controls)


def relaxed_velocity(a: torch.Tensor, B: torch.Tensor, E: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """(alpha [N], W [N, N], F [N, N], t [N + 1]) of the relaxed tableau (a, B, E), float64, differentiable.

    Basis [z, v_0..v_{N-1}, dv_0..dv_{N-1}]; D_k = t_k u_k + (1 - t_k) v_k, D_k^c - D_k^u = (1 - t_k) dv_k; x_k = t_k u_k."""
    f64 = torch.float64
    a, B, E = a.to(f64), B.to(f64), E.to(f64)
    n = B.shape[1]
    t = flow_time(a)
    eye = torch.eye(2 * n + 1, dtype=f64, device=a.device)
    rows, outs, deltas = [], [], []
    for k in range(n + 1):
        u = a[k] * eye[0]
        for j, d in enumerate(outs):
            u = u + B[k, j] * d
        for j, d in enumerate(deltas):
            u = u + E[k, j] * d
        rows.append(t[k] * u)
        if k < n:
            outs.append(t[k] * u + (1 - t[k]) * eye[k + 1])
            deltas.append((1 - t[k]) * eye[n + 1 + k])
    X = torch.stack(rows[1:])
    return X[:, 0] / (1 - t[0]), X[:, 1:n + 1], X[:, n + 1:], t


def rollout(parts, z: torch.Tensor, alpha, W, F, t, grad: bool = False) -> torch.Tensor:
    """x_N from unit noise z; parts(u, sigma) = (D, D^c - D^u). Coefficients 0-dim (shared) as velocity_form.rollout, or with a
    leading per-sample dimension (alpha [m, N], W / F [m, N, N], t [m, N + 1]: per-sample copies for per-sample gradients)."""
    per = alpha.dim() == 2
    shape = (-1,) + (1,) * (z.dim() - 1)
    c = (lambda v: v.to(z.dtype).view(shape)) if per else (lambda v: v)  # noqa: E731
    ix = (lambda m, *i: m[(slice(None),) + i]) if per else (lambda m, *i: m[i])  # noqa: E731
    x0 = c(1 - ix(t, 0)) * z
    x, vs, dvs = x0, [], []
    for k in range(W.shape[-1]):
        tk = ix(t, k)
        u, sigma = x / c(tk), c(level(tk)).to(x.dtype)
        d, dd = checkpoint(parts, u, sigma, use_reentrant=False) if grad else parts(u, sigma)
        vs.append((d - x) / c(1 - tk))
        dvs.append(dd / c(1 - tk))
        x = c(ix(alpha, k)) * x0
        for j, v in enumerate(vs):
            x = x + c(ix(W, k, j)) * v
        for j, v in enumerate(dvs):
            x = x + c(ix(F, k, j)) * v
    return x


def generate_from(backbone, alpha, W, F, t, z, y, grad: bool = False) -> torch.Tensor:
    """Samples of relaxed velocity coefficients (shared or per-sample) on a backbone, as velocity_form.generate."""
    dev = z.device
    alpha, W, F, t = (v.to(dev) for v in (alpha, W, F, t))
    x = rollout(lambda u, s: backbone.denoise_parts(u, s, y), z, alpha, W, F, t, grad)
    if alpha.dim() == 2:
        shape = (-1,) + (1,) * (z.dim() - 1)
        te = t[:, -1]
        return backbone.sample_from(x / te.to(z.dtype).view(shape), level(te).to(z.dtype).view(shape))
    t_end = t[-1]
    return backbone.sample_from(x / t_end, level(t_end).to(z.dtype))


class RelaxedGuidance:
    """S2 point (free endpoint) plus E. params: log_a, free_B (the S2 point's own leaves) and E [N+1, N] (entries j < k)."""

    name = NAME

    def __init__(self, s2: control_spaces.S2FullHistory, guidance: float, E=None):
        assert s2.tab.end is None, "the relaxed sampler is built on the free-endpoint S2"
        self.s2, self.guidance = s2, float(guidance)
        tab = s2.tab
        n = tab.free_B.shape[1]
        self.n, self.dtype, self.device = n, tab.free_B.dtype, tab.free_B.device
        self.mask = torch.ones(n + 1, n, dtype=self.dtype, device=self.device).tril(-1)
        E = torch.zeros(n + 1, n) if E is None else torch.as_tensor(np.asarray(E, np.float64))
        self.params = dict(log_a=tab.log_a, free_B=tab.free_B, E=(E.to(self.dtype).to(self.device) * self.mask).requires_grad_())

    @classmethod
    def euler(cls, backbone, n: int, dtype=torch.float32) -> "RelaxedGuidance":
        """The S2 Euler / DDIM start with E = 0 (the standard initialization; never a trained control)."""
        return cls(control_spaces.euler("S2_full_history", backbone, n, dtype=dtype), backbone.guidance)

    def parameters(self) -> list[torch.Tensor]:
        return list(self.params.values())

    def groups(self, lr_grid: float, lr_weights: float) -> list[dict]:
        """Adam groups as the S2 space: levels at lr_grid, tableau weights (free_B, E) at lr_weights."""
        return [dict(params=[self.params["log_a"]], lr=lr_grid), dict(params=[self.params["free_B"], self.params["E"]], lr=lr_weights)]

    def tableau(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(a, B, E) in float64, differentiable."""
        a, B = self.s2.tab.build(torch.float64)
        return a, B, self.params["E"].double() * self.mask.double()

    def velocity(self) -> tuple[torch.Tensor, ...]:
        return relaxed_velocity(*self.tableau())

    def generate(self, backbone, z, y, grad: bool = False) -> torch.Tensor:
        return generate_from(backbone, *self.velocity(), z, y, grad)

    def progress(self) -> str:
        a, B, E = self.tableau()
        return f"a_N {a[-1].item():.3g} |E|max {E.abs().max().item():.3g} s_j {[round(v, 3) for v in per_step_scale(B, E, self.guidance)]}"

    def state(self) -> dict:
        p = {k: v.detach().double().tolist() for k, v in self.params.items()}
        return dict(space=NAME, sampler_version=METHOD_VERSION, params=p, constants=dict(a0=self.s2.tab.a0, guidance=self.guidance))


def per_step_scale(B: torch.Tensor, E: torch.Tensor, s: float) -> list[float]:
    """Least-squares per-step guidance s_j: E[:, j] ~ (s_j - s) B[:, j] (module doc)."""
    B, E = B.detach().double(), E.detach().double()
    return [s + float((E[:, j] * B[:, j]).sum() / B[:, j].square().sum()) for j in range(B.shape[1])]


def strengths(B: torch.Tensor, E: torch.Tensor, s: float) -> dict:
    """Bc, Bu, per-entry strength Bc / (Bc + Bu) (None off the entries j < k), per-step scale, output-row strength."""
    B, E = B.detach().double().cpu(), E.detach().double().cpu()
    Bc, Bu = s * B + E, (1 - s) * B - E
    n = B.shape[1]
    strength = [[float(Bc[k, j] / B[k, j]) if j < k else None for j in range(n)] for k in range(n + 1)]
    return dict(Bc=Bc.tolist(), Bu=Bu.tolist(), strength=strength, per_step_scale=per_step_scale(B, E, s), output_row_strength=strength[n])


def save(path, point: RelaxedGuidance, **meta) -> None:
    """Control JSON: space NAME, params and constants (restore()), both forms and the learned guidance strengths."""
    a, B, E = (v.detach() for v in point.tableau())
    alpha, W, F, t = (v.detach() for v in relaxed_velocity(a, B, E))
    out = dict(meta, **point.state(), velocity_form=dict(alpha=alpha.tolist(), W=W.tolist(), F=F.tolist(), t=t.tolist()),
               denoiser_form=dict(a=a.tolist(), B=B.tolist(), E=E.tolist()), guidance_strength=strengths(B, E, point.guidance))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(stamp(out), indent=1))


def restore(saved: dict, dtype=torch.float32, device="cpu") -> RelaxedGuidance:
    """The relaxed point of a saved control (NAME), or E = 0 on a free-endpoint S2 control (the CFG-consistent point)."""
    if saved.get("space") == NAME:
        c, p = saved["constants"], saved["params"]
        s2 = control_spaces.restore(dict(space="S2_full_history", params=dict(log_a=p["log_a"], free_B=p["free_B"]), constants=dict(a0=c["a0"])),
                                    dtype, device)
        return RelaxedGuidance(s2, c["guidance"], p["E"])
    assert saved.get("space") == "S2_full_history" and "fixed_endpoint" not in saved["constants"], "needs a free-endpoint S2 control"
    import backbones
    return RelaxedGuidance(control_spaces.restore(saved, dtype, device), backbones.nominal_guidance(saved["model"]))


def coordinates(point: RelaxedGuidance) -> list[tuple[str, int, str, str]]:
    """Free coordinates (param, flat index, label, block): block 'own' = S2's (log a, free_B below the sub-diagonal), 'E' = the
    relaxation (entries j < k)."""
    n, out = point.n, []
    out += [("log_a", k, f"log a_{k + 1}", "own") for k in range(n)]
    out += [("free_B", k * n + j, f"B[{k},{j}]", "own") for k in range(n + 1) for j in range(n) if j <= k - 2]
    out += [("E", k * n + j, f"E[{k},{j}]", "E") for k in range(n + 1) for j in range(n) if j < k]
    return out
