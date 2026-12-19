"""Scalar solver weights relaxed to structured operators on a fixed basis of latent-space projections (Directive O).

    x_{k+1} = x_0 + sum_{j <= k} B_kj v_j,   B_kj = sum_m u_kjm P_m,   sum_m P_m = identity,   P_m orthogonal projections.

Bases (image latents [C, H, H]; every P_m is diagonal in (channel, 2-D frequency)):
  frequency<F>           F radial bands of every channel's 2-D FFT, F = 4 or 8: equal radius width (H / 2) / F, corners in the last band
  channel                one projection per latent channel
  channel_frequency<F>   their products
F = 8 refines F = 4, so channel_frequency8 (the cells) refines every other basis.

S2Structured: the trainable sampler. Every projection m has its own copy B_m of S2's tableau weights (tableau.Tableau: entries below
the sub-diagonal free, the sub-diagonal from the row sums), the noise levels a_1..a_N are shared (the network has one level per call).
So each P_m component is an S2 sampler, alpha = 1 and sum_j u_kjm = t_{k+1} - t_0 hold per projection, and with all copies equal it is
exactly S2. The standard start (euler) gives every copy S2's own start. No extra network calls.
Rollout: S2's arithmetic (velocity_form.rollout) on the mean weights over m, plus sum_j sum_m (u_kjm - mean) P_m v_j, which is exactly
zero when the copies are equal: the start reproduces S2 bit for bit.
"""
import json
from pathlib import Path

import numpy as np
import torch

import control_spaces
import velocity_form as vform
from provenance import stamp
from velocity_form import level

BASES = ("frequency4", "frequency8", "channel", "channel_frequency4", "channel_frequency8")
FINE = 8
NAME = "S2_structured_weights"
METHOD_VERSION = "s2_structured_weights_v1"


def radial_band(size: int, bands: int = FINE, device="cpu") -> torch.Tensor:
    """[H, H] band index of every 2-D FFT frequency (fft2 layout)."""
    f = torch.fft.fftfreq(size, device=device, dtype=torch.float64) * size
    r = (f[:, None] ** 2 + f[None] ** 2).sqrt()
    return (r / (size / 2 / bands)).floor().long().clamp_max(bands - 1)


def grouping(basis: str, channels: int, device="cpu") -> torch.Tensor:
    """[channels, FINE] -> projection index m of basis: which P_m each (channel, fine band) cell belongs to."""
    c, f = torch.arange(channels, device=device)[:, None], torch.arange(FINE, device=device)[None]
    if basis == "channel":
        return c.expand(channels, FINE).clone()
    bands = int(basis[-1])
    band = f // (FINE // bands)
    return (c * bands + band if basis.startswith("channel_frequency") else band.expand(channels, FINE)).clone()


class Projections:
    """The projections P_m of a basis on latents [C, H, H]; index [C, H, H] (fft2 layout) gives each coefficient's m."""

    def __init__(self, basis: str, shape: tuple[int, ...], device="cpu"):
        C, H, _ = shape
        self.basis, self.shape = basis, tuple(shape)
        self.index = grouping(basis, C, device)[:, radial_band(H, device=device)]
        self.count = int(self.index.max()) + 1
        self.rank = torch.bincount(self.index.flatten(), minlength=self.count).double()
        self.half = self.index[..., :H // 2 + 1]  # rfft2 layout

    def spectrum(self, s: torch.Tensor) -> torch.Tensor:
        return torch.fft.rfft2(s)

    def combine(self, weights: list[torch.Tensor], spectra: list[torch.Tensor]) -> torch.Tensor:
        """sum_j sum_m weights[j][m] P_m s_j from the rfft2 spectra of the s_j."""
        total = sum(w.to(S.real.dtype)[self.half] * S for w, S in zip(weights, spectra))
        return torch.fft.irfft2(total, s=self.shape[1:])


class S2Structured:
    """params: log_a [N] (shared levels) and free_B [M, N+1, N] (one S2 weight copy per projection)."""

    def __init__(self, basis: str, shape: tuple[int, ...], s2: control_spaces.S2FullHistory, free_B=None):
        tab = s2.tab
        assert tab.end is None, "built on the free-endpoint S2"
        self.proj = Projections(basis, shape, tab.free_B.device)
        self.basis, self.a0, self.below, self.sub, self.n = basis, tab.a0, tab.below.double(), tab.sub.double(), tab.free_B.shape[1]
        start = tab.free_B.detach()[None].repeat(self.proj.count, 1, 1) if free_B is None else torch.as_tensor(np.asarray(free_B, np.float64))
        self.params = dict(log_a=tab.log_a, free_B=start.to(tab.free_B).clone().requires_grad_())

    @classmethod
    def euler(cls, backbone, n: int, basis: str, shape: tuple[int, ...]) -> "S2Structured":
        """S2's standard start in every projection (never a trained control)."""
        return cls(basis, shape, control_spaces.euler("S2_full_history", backbone, n))

    def groups(self, lr_grid: float, lr_weights: float) -> list[dict]:
        return [dict(params=[self.params["log_a"]], lr=lr_grid), dict(params=[self.params["free_B"]], lr=lr_weights)]

    @property
    def parameter_count(self) -> int:
        """Learned numbers: N levels + M N (N - 1) / 2 weights."""
        return self.n + self.proj.count * int(self.below.sum())

    def tableaus(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(a [N+1], B [M, N+1, N]) in float64, differentiable: tableau.Tableau.build per projection."""
        log_a = self.params["log_a"].double()
        a = torch.cat([log_a.new_full((1,), self.a0), log_a.exp()])
        B = self.params["free_B"].double() * self.below
        return a, B + self.sub * (1 - a / self.a0 - B.sum(2))[:, :, None]

    def velocity(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(alpha [N], W [M, N, N], t [N+1]); alpha = 1 up to round-off, the same for every projection."""
        a, B = self.tableaus()
        forms = [vform.denoiser_to_velocity(a, b) for b in B]
        return forms[0].alpha, torch.stack([f.W for f in forms]), forms[0].t

    def generate(self, backbone, z: torch.Tensor, y, grad: bool = False) -> torch.Tensor:
        alpha, W, t = self.velocity()
        x = rollout(lambda u, sigma: backbone.denoise(u, sigma, y), z, alpha, W, t, self.proj, grad)
        return backbone.sample_from(x / t[-1], level(t[-1]).to(z.dtype))

    def progress(self) -> str:
        with torch.no_grad():
            a, B = self.tableaus()
            return f"a_N {a[-1].item():.3g} spread {(B - B.mean(0)).abs().max().item():.3g}"


def rollout(denoise, z: torch.Tensor, alpha: torch.Tensor, W: torch.Tensor, t: torch.Tensor, proj: Projections, grad: bool = False) -> torch.Tensor:
    """x_N from unit noise z (module doc); W [M, N, N]."""
    mean = W.mean(0)
    dev = W - mean
    x0 = (1 - t[0]) * z
    x, vs, spectra = x0, [], []
    for k in range(W.shape[1]):
        vs.append(vform.velocity(denoise, x, t[k], None, grad))
        spectra.append(proj.spectrum(vs[-1]))
        x = alpha[k] * x0
        for j, v in enumerate(vs):
            x = x + mean[k, j] * v
        x = x + proj.combine([dev[:, k, j] for j in range(k + 1)], spectra)
    return x


def save(path, point: S2Structured, **meta) -> None:
    a, B = (v.detach() for v in point.tableaus())
    alpha, W, t = (v.detach() for v in point.velocity())
    out = dict(meta, space=NAME, sampler_version=METHOD_VERSION, basis=point.basis, shape=point.proj.shape,
               params={k: v.detach().double().tolist() for k, v in point.params.items()}, constants=dict(a0=point.a0),
               parameter_count=point.parameter_count, projection_ranks=point.proj.rank.tolist(),
               velocity_form=dict(alpha=alpha.tolist(), W=W.tolist(), t=t.tolist()), denoiser_form=dict(a=a.tolist(), B=B.tolist()))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(stamp(out), indent=1))


def restore(saved: dict, device="cuda") -> S2Structured:
    p = saved["params"]
    s2 = control_spaces.restore(dict(space="S2_full_history", constants=saved["constants"],
                                     params=dict(log_a=p["log_a"], free_B=p["free_B"][0])), torch.float32, device)
    return S2Structured(saved["basis"], tuple(saved["shape"]), s2, p["free_B"])
