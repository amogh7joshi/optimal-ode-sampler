"""Four nested control spaces over the velocity_form update (velocity_form.py), U1 within U2 within U3 within U4.

| class                  | identifier                | restrictions                                                     |
| S1RestrictedHistory    | S1_restricted_history     | restricted_denoiser_history; constant_velocity_exactness         |
| S2FullHistory          | S2_full_history           | constant_velocity_exactness                                      |
| S3UnrestrictedWeights  | S3_unrestricted_weights   | fixed_initial_scale                                              |
| S4UnrestrictedCausal   | S4_unrestricted_causal    | causality only (the general BNS update parameterization; not the |
|                        |                           | published BNS algorithm)                                         |

All four learn the evaluation times and keep grid_coupling; t_0 (the backbone's start level a0) is fixed. Each class maps
its free parameters to (alpha, W, t) (velocity()) and to the denoiser_form (denoiser()), starts from Euler on
backbone.grid (euler()), and embeds its point exactly in the next space (embed()). Proofs: docs/control_spaces_math.md.

- S1: the historical restricted denoiser-history solver of results/experiments/edm2_img512/scripts/oc_edm2.py (rollout,
  mask, sigmas_from_w): u_{k+1} = r_k u_k + (1 - r_k) sum_{j=k-2..k} c_kj D_j, weights summing to 1, the newest one
  implied (C[k, :k] free on the two previous outputs). fixed_endpoint=True: its softmax step grid in log sigma from a0 to
  a_end (historical regression only). fixed_endpoint=False (experiment arm): free log sigma_1..sigma_N, as S2.
- S2: tableau.Tableau's free coordinates (log a_1..a_N, B below its sub-diagonal) and Tableau.build: the paper solver.
  end=SIGMA (constraint fixed_endpoint, experiment arm A2): a_N held at SIGMA, log a_1..a_{N-1} and B free as in the free arm;
  the sub-diagonal B[N, N-1] still follows from the row sum. Its Euler start is ddim on backbone.grid with grid[-1] = SIGMA.
- S3: alpha = 1, W free, log sigma of t_1..t_{N-1}; the terminal t_N is free only when the sample depends on it
  (sample_from(x_N / t_N, sigma_N) = x_N for flow backbones: redundant, fixed; = x_N / t_N for VE backbones: free).
- S4: alpha, W free, log sigma of t_1..t_{N-1}; t_N fixed (absorbed by alpha_{N-1} and W[N-1]).
"""
import json
from pathlib import Path

import numpy as np
import torch

import tableau
try:
    from provenance import stamp
except ImportError:  # imported without src/ on sys.path: load the sibling file directly
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("provenance", __import__("pathlib").Path(__file__).with_name("provenance.py"))
    _prov = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_prov)
    stamp = _prov.stamp
import velocity_form as vform
from velocity_form import DenoiserForm, VelocityForm, flow_time, level

SPACES = ("S1_restricted_history", "S2_full_history", "S3_unrestricted_weights", "S4_unrestricted_causal")


def history_mask(n: int, device="cpu") -> torch.Tensor:
    """Free entries of C in S1: C[k, k-1] and C[k, k-2] (oc_edm2.mask)."""
    return (torch.ones(n, n, device=device).tril(-1) - torch.ones(n, n, device=device).tril(-3))


def terminal_changes_output(backbone) -> bool:
    """Whether sample_from(x / t, sigma(t)) depends on the terminal time t (VE backbones) or not (flow backbones)."""
    x = torch.ones(1, dtype=torch.float64)
    t1, t2 = torch.tensor(0.5, dtype=torch.float64), torch.tensor(0.25, dtype=torch.float64)
    return not torch.allclose(backbone.sample_from(x / t1, level(t1)), backbone.sample_from(x / t2, level(t2)))


def tensor(v, dtype, device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(v, dtype=np.float64) if not torch.is_tensor(v) else v.detach(), device=device).to(dtype).clone()


class Space:
    """Shared interface. params: ordered dict of free coordinates; grid_params: the ones on the time grid (LR_GRID)."""

    name, grid_params = "", ()

    def __init__(self, dtype: torch.dtype, device):
        self.dtype, self.device, self.params = dtype, device, {}

    def parameters(self) -> list[torch.Tensor]:
        return list(self.params.values())

    def groups(self, lr_grid: float, lr_weights: float) -> list[dict]:
        """Adam groups: time coordinates at lr_grid, weights at lr_weights (shooting.LR_GRID, LR_WEIGHTS)."""
        grid = [p for k, p in self.params.items() if k in self.grid_params]
        rest = [p for k, p in self.params.items() if k not in self.grid_params]
        return [dict(params=grid, lr=lr_grid), dict(params=rest, lr=lr_weights)]

    def velocity(self) -> VelocityForm:
        """(alpha, W, t) in float64, differentiable in the parameters."""
        raise NotImplementedError

    def denoiser(self) -> DenoiserForm:
        return vform.velocity_to_denoiser(self.velocity())

    def generate(self, backbone, z: torch.Tensor, y: torch.Tensor | None, grad: bool = False) -> torch.Tensor:
        return vform.generate(backbone, self.velocity(), z, y, grad)

    def embed(self, backbone=None) -> "Space":
        """The same solver as a point of the next space. backbone decides whether S3 optimizes t_N (default: it does)."""
        raise NotImplementedError

    def constants(self) -> dict:
        """Fixed (non-learned) coordinates, enough with params to rebuild the point."""
        raise NotImplementedError

    def state(self) -> dict:
        return dict(space=self.name, params={k: p.detach().double().tolist() for k, p in self.params.items()}, constants=self.constants())

    def progress(self) -> str:
        return f"sigma_N {float(level(self.velocity().t[-1].double())):.3g}"


class S1RestrictedHistory(Space):
    """Restricted denoiser history (last three outputs) on a learned level grid; fixed_endpoint switch (see module doc)."""

    name = "S1_restricted_history"

    def __init__(self, a0: float, a_end: float, grid: torch.Tensor, C: torch.Tensor, fixed_endpoint: bool, dtype=torch.float32, device="cpu"):
        """grid: logits w [N] (fixed_endpoint, oc_edm2.sigmas_from_w) or log sigma_1..sigma_N [N] (free terminal)."""
        super().__init__(dtype, device)
        self.a0, self.a_end, self.fixed_endpoint = float(a0), float(a_end), bool(fixed_endpoint)
        self.grid_params = ("w",) if fixed_endpoint else ("log_a",)
        self.params = {self.grid_params[0]: tensor(grid, dtype, device).requires_grad_(), "C": tensor(C, dtype, device).requires_grad_()}
        self.mask = history_mask(len(grid), device).to(dtype)

    @classmethod
    def euler(cls, backbone, n: int, fixed_endpoint: bool, dtype=torch.float32, device=None) -> "S1RestrictedHistory":
        """DDIM / Euler on backbone.grid: C = 0 (oc_edm2.init_params('ddim'))."""
        g = backbone.grid(n)
        if fixed_endpoint:
            h = -np.diff(np.log(g))
            grid = np.log(h / h.sum())
        else:
            grid = np.log(g[1:])
        return cls(g[0], backbone.a_end, grid, np.zeros((n, n)), fixed_endpoint, dtype, device or backbone.device)

    @classmethod
    def from_levels(cls, sigmas, C, fixed_endpoint: bool, a_end: float | None = None, dtype=torch.float64, device="cpu") -> "S1RestrictedHistory":
        """From a stored level grid sigma_0..sigma_N and C (historical control JSONs: 'sigmas', 'C')."""
        sig = np.asarray(sigmas, np.float64)
        if fixed_endpoint:
            dt = -np.diff(np.log(sig)) / np.log(sig[0] / sig[-1])
            return cls(sig[0], sig[-1] if a_end is None else a_end, np.log(dt), C, True, dtype, device)
        return cls(sig[0], sig[-1] if a_end is None else a_end, np.log(sig[1:]), C, False, dtype, device)

    def levels(self) -> torch.Tensor:
        """sigma_0..sigma_N in float64; fixed_endpoint: oc_edm2.sigmas_from_w with log a0, log a_end."""
        if self.fixed_endpoint:
            w = self.params["w"].double()
            lmax, lmin = np.log(self.a0), np.log(self.a_end)
            frac = torch.cumsum(torch.softmax(w, 0), 0)
            return torch.cat([torch.full((1,), lmax, dtype=w.dtype, device=w.device), lmax + frac * (lmin - lmax)]).exp()
        log_a = self.params["log_a"].double()
        return torch.cat([log_a.new_full((1,), self.a0), log_a.exp()])

    def history(self) -> torch.Tensor:
        """Masked C as the historical rollout uses it (Cf * M)."""
        return self.params["C"] * self.mask

    def denoiser(self) -> DenoiserForm:
        """(a, B) of the DDIM recursion: B[k+1] = r_k B[k] + (1 - r_k) [C[k, :k], 1 - sum C[k, :k], 0 ...]."""
        a, C = self.levels(), self.history().double()
        n = C.shape[0]
        rows = [torch.zeros(n, dtype=a.dtype, device=a.device)]
        for i in range(n):
            wts = torch.cat([C[i, :i], (1 - C[i, :i].sum()).view(1), C.new_zeros(n - i - 1)])
            r = a[i + 1] / a[i]
            rows.append(r * rows[i] + (1 - r) * wts)
        return DenoiserForm(a, torch.stack(rows))

    def velocity(self) -> VelocityForm:
        d = self.denoiser()
        return vform.denoiser_to_velocity(d.a, d.B)

    def embed(self, backbone=None) -> "S2FullHistory":
        d = self.denoiser()
        return S2FullHistory(d.a, d.B, self.dtype, self.device)

    def constants(self) -> dict:
        return dict(a0=self.a0, a_end=self.a_end, fixed_endpoint=self.fixed_endpoint)


class S2FullHistory(Space):
    """The paper solver: tableau.Tableau's coordinates and build, read out in velocity_form."""

    name, grid_params = "S2_full_history", ("log_a",)

    def __init__(self, a, B, dtype=torch.float32, device="cpu", end: float | None = None):
        """end: fixed terminal level (constraint fixed_endpoint); None: a_N is the free coordinate log a_N."""
        super().__init__(dtype, device)
        a_np, B_np = (v.detach().double().cpu().numpy() if torch.is_tensor(v) else np.asarray(v, np.float64) for v in (a, B))
        self.tab = tableau.Tableau(a_np, B_np, device=device, end=end)
        if dtype != torch.float32:  # Tableau stores float32; recast from the float64 source
            self.tab.log_a = torch.tensor(np.log(a_np[1:] if end is None else a_np[1:-1]), dtype=dtype, device=device).requires_grad_()
            self.tab.free_B = (torch.tensor(B_np, dtype=dtype, device=device) * self.tab.below.to(dtype)).requires_grad_()
            self.tab.below, self.tab.sub = self.tab.below.to(dtype), self.tab.sub.to(dtype)
        self.params = dict(log_a=self.tab.log_a, free_B=self.tab.free_B)

    @classmethod
    def euler(cls, backbone, n: int, dtype=torch.float32, device=None, end: float | None = None) -> "S2FullHistory":
        """end: fixed terminal level; the start is then ddim on backbone.grid(n) with its last level replaced by end."""
        grid = backbone.grid(n)
        if end is not None:
            grid = np.concatenate([grid[:-1], [float(end)]])
        return cls(*tableau.ddim(grid), dtype, device or backbone.device, end)

    def denoiser(self) -> DenoiserForm:
        return DenoiserForm(*self.tab.build(torch.float64))

    def velocity(self) -> VelocityForm:
        d = self.denoiser()
        return vform.denoiser_to_velocity(d.a, d.B)

    def embed(self, backbone=None) -> "S3UnrestrictedWeights":
        """alpha = 1 exactly (S2's alpha is 1 up to round-off); t_N is carried, as a coordinate or as the fixed value."""
        vf = vform.denoiser_to_velocity(*self.tab.build(torch.float64))
        free = True if backbone is None else terminal_changes_output(backbone)
        return S3UnrestrictedWeights(self.tab.a0, vf.t[1:], vf.W, free, self.dtype, self.device)

    def constants(self) -> dict:
        return dict(a0=self.tab.a0) if self.tab.end is None else dict(a0=self.tab.a0, fixed_endpoint=self.tab.end)


class S3UnrestrictedWeights(Space):
    """alpha = 1, W free (lower triangular), evaluation times free; terminal free only if it changes the sample."""

    name, grid_params = "S3_unrestricted_weights", ("log_a",)

    def __init__(self, a0: float, t: torch.Tensor, W: torch.Tensor, free_terminal: bool | None, dtype=torch.float32, device="cpu"):
        """t: t_1..t_N (float64); with free_terminal=False t_N is kept fixed at t[-1]."""
        super().__init__(dtype, device)
        t = torch.as_tensor(t, dtype=torch.float64).detach().cpu()
        self.a0, self.free_terminal = float(a0), bool(free_terminal)
        self.t_end = float(t[-1])
        log_a = torch.log(level(t if self.free_terminal else t[:-1]))
        self.params = dict(log_a=tensor(log_a, dtype, device).requires_grad_(), W=tensor(torch.as_tensor(W).double().tril(), dtype, device).requires_grad_())
        self.tril = torch.ones(len(t), len(t), dtype=dtype, device=device).tril()

    @classmethod
    def euler(cls, backbone, n: int, dtype=torch.float32, device=None) -> "S3UnrestrictedWeights":
        """The DDIM / Euler tableau of S1 and S2 (tableau.ddim on backbone.grid), embedded exactly."""
        vf = vform.denoiser_to_velocity(*(torch.tensor(v, dtype=torch.float64) for v in tableau.ddim(backbone.grid(n))))
        return cls(backbone.grid(n)[0], vf.t[1:], vf.W, terminal_changes_output(backbone), dtype, device or backbone.device)

    def times(self) -> torch.Tensor:
        log_a = self.params["log_a"].double()
        parts = [flow_time(log_a.new_full((1,), self.a0)), flow_time(log_a.exp())]
        return torch.cat(parts if self.free_terminal else parts + [log_a.new_full((1,), self.t_end)])

    def velocity(self) -> VelocityForm:
        W = (self.params["W"] * self.tril).double()
        return VelocityForm(torch.ones_like(W[:, 0]), W, self.times())

    def embed(self, backbone=None) -> "S4UnrestrictedCausal":
        vf = self.velocity()
        return S4UnrestrictedCausal(self.a0, vf.t[1:].detach().double(), vf.alpha, vf.W, self.dtype, self.device)

    def constants(self) -> dict:
        return dict(a0=self.a0, t_end=self.t_end, free_terminal=self.free_terminal)


class S4UnrestrictedCausal(Space):
    """alpha, W free (lower triangular), evaluation times free; terminal fixed (redundant)."""

    name, grid_params = "S4_unrestricted_causal", ("log_a",)

    def __init__(self, a0: float, t: torch.Tensor, alpha: torch.Tensor, W: torch.Tensor, dtype=torch.float32, device="cpu"):
        """t: t_1..t_N (float64); t_N is kept fixed."""
        super().__init__(dtype, device)
        t = torch.as_tensor(t, dtype=torch.float64).detach().cpu()
        self.a0, self.t_end = float(a0), float(t[-1])
        self.params = dict(log_a=tensor(torch.log(level(t[:-1])), dtype, device).requires_grad_(), alpha=tensor(alpha, dtype, device).requires_grad_(),
                           W=tensor(torch.as_tensor(W).detach().double().tril(), dtype, device).requires_grad_())
        self.tril = torch.ones(len(t), len(t), dtype=dtype, device=device).tril()

    @classmethod
    def euler(cls, backbone, n: int, dtype=torch.float32, device=None) -> "S4UnrestrictedCausal":
        """The DDIM / Euler tableau of S1 and S2 (tableau.ddim on backbone.grid), embedded exactly."""
        vf = vform.denoiser_to_velocity(*(torch.tensor(v, dtype=torch.float64) for v in tableau.ddim(backbone.grid(n))))
        return cls(backbone.grid(n)[0], vf.t[1:], torch.ones(n, dtype=torch.float64), vf.W, dtype, device or backbone.device)

    def velocity(self) -> VelocityForm:
        log_a = self.params["log_a"].double()
        t = torch.cat([flow_time(log_a.new_full((1,), self.a0)), flow_time(log_a.exp()), log_a.new_full((1,), self.t_end)])
        return VelocityForm(self.params["alpha"].double(), (self.params["W"] * self.tril).double(), t)

    def embed(self, backbone=None) -> "S4UnrestrictedCausal":
        raise ValueError("S4_unrestricted_causal is the largest space")

    def constants(self) -> dict:
        return dict(a0=self.a0, t_end=self.t_end)


CLASSES = dict(zip(SPACES, (S1RestrictedHistory, S2FullHistory, S3UnrestrictedWeights, S4UnrestrictedCausal)))


def euler(space: str, backbone, n: int, fixed_endpoint: bool = False, dtype=torch.float32, device=None, endpoint: float | None = None) -> Space:
    """The Euler / DDIM point of a space on backbone.grid(n): the common initialisation (Euler lies in S1).
    fixed_endpoint: S1 its historical switch; S2 a_N held at endpoint (default backbone.a_end)."""
    if space == "S1_restricted_history":
        assert endpoint is None, "S1's fixed endpoint is backbone.a_end"
        return S1RestrictedHistory.euler(backbone, n, fixed_endpoint, dtype, device)
    if space == "S2_full_history":
        assert fixed_endpoint or endpoint is None, "endpoint needs fixed_endpoint"
        return S2FullHistory.euler(backbone, n, dtype, device, (backbone.a_end if endpoint is None else endpoint) if fixed_endpoint else None)
    assert not fixed_endpoint, "fixed_endpoint is an S1 / S2 switch"
    return CLASSES[space].euler(backbone, n, dtype, device)


def embed_into(point: Space, space: str, backbone=None) -> Space:
    """Embed point into a larger (or the same) space by successive exact embeddings."""
    while point.name != space:
        assert SPACES.index(point.name) < SPACES.index(space), f"{point.name} is not contained in {space}"
        point = point.embed(backbone)
    return point


def save(path: str | Path, point: Space, **meta) -> None:
    """Control JSON of a space point: space identifier, free params and constants, and both forms (float64)."""
    vf, df = point.velocity().to(torch.float64), point.denoiser()
    out = dict(meta, **point.state(),
               velocity_form=dict(alpha=vf.alpha.tolist(), W=vf.W.tolist(), t=vf.t.tolist(), tau=None if vf.tau is None else vf.tau.tolist()),
               denoiser_form=dict(a=df.a.tolist(), B=df.B.tolist(), s=None if df.s is None else df.s.tolist(), end=None if df.end is None else float(df.end)))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(stamp(out), indent=1))


def restore(saved: dict, dtype=torch.float32, device="cpu") -> Space:
    """The space point of a saved control (for warm starts and gradients in its own coordinates)."""
    p, c, cls = saved["params"], saved["constants"], CLASSES[saved["space"]]
    if cls is S1RestrictedHistory:
        grid = p["w"] if c["fixed_endpoint"] else p["log_a"]
        return cls(c["a0"], c["a_end"], grid, p["C"], c["fixed_endpoint"], dtype, device)
    if cls is S2FullHistory:
        end = c.get("fixed_endpoint")
        n = len(p["log_a"]) + (end is not None)
        point = cls(np.ones(n + 1), np.zeros((n + 1, n)), dtype, device, end)
        point.tab.a0 = c["a0"]
        with torch.no_grad():
            point.tab.log_a.copy_(torch.tensor(p["log_a"])), point.tab.free_B.copy_(torch.tensor(p["free_B"]))
        return point
    t = flow_time(torch.tensor(p["log_a"], dtype=torch.float64).exp())
    if cls is S3UnrestrictedWeights:
        t = t if c["free_terminal"] else torch.cat([t, torch.tensor([c["t_end"]], dtype=torch.float64)])
        return cls(c["a0"], t, torch.tensor(p["W"]), c["free_terminal"], dtype, device)
    return cls(c["a0"], torch.cat([t, torch.tensor([c["t_end"]], dtype=torch.float64)]), torch.tensor(p["alpha"]), torch.tensor(p["W"]), dtype, device)


def load(path: str | Path, device="cpu") -> tuple[VelocityForm, dict]:
    """(velocity_form, metadata) of a control JSON: a space control (this module) or a tableau control (a, B, optional s)."""
    meta = json.loads(Path(path).read_text())
    if "space" in meta:
        v = meta.pop("velocity_form")
        f = lambda x: None if x is None else torch.tensor(x, dtype=torch.float64, device=device)
        return VelocityForm(f(v["alpha"]), f(v["W"]), f(v["t"]), f(v["tau"])), meta
    a, B = (torch.tensor(meta.pop(k), dtype=torch.float64, device=device) for k in ("a", "B"))
    s = meta.pop("s", None)
    return vform.denoiser_to_velocity(a, B, None if s is None else torch.tensor(s, dtype=torch.float64, device=device)), meta
