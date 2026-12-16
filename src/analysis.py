"""Measurements of a learned control on the held-out test split (scripts/analyze_control.py; docs/cribs/DIRECTIVE_CFG_ABLATION.md).

Everything on the first n noises of the backbone's test split (its teacher data), networks in fp32 with TF32 off
(endpoint.strict), coefficients in float64, losses and kernel sums in fp64. x = final sample in the model's sample space
(the SiT latent), ref = the teacher sample of the same noise and label.

- J_mmd: the training cost (backbone.cost() features and kernel against the bank). J_mse: paired MSE, mean over samples and
  elements of (x_i - ref_i)^2 (shooting.py's mse objective on the test split).
- Per-sample gradients (analytic/feedback/scripts/fb.py per_sample): each sample gets its own copy of the velocity_form
  coefficients (alpha, W, t) (rollout_copies, the arithmetic of velocity_form.generate), so one backward gives
  g_i = dl_i / d(coefficients of sample i). MSE: l_i = mean_d (x_i - ref_i)^2. MMD (batch coupled): lam = dJ_mmd / dfeatures
  over all n samples, g_i = n J_i^T lam_i, so that mean_i g_i = dJ_mmd / dcoefficients. A space's free coordinates theta
  enter through the Jacobian of point.velocity(): g_i(theta) = (dcoefficients / dtheta)^T g_i.
- Cancellation (analytic/feedback/scripts/fb_analyze.py spread): ratio = ||mean_i g_i|| / mean_i ||g_i||,
  var_fraction = 1 - ||mean_i g_i||^2 / mean_i ||g_i||^2, in the control's own free coordinates (all, and per parameter).
- Excluded directions: coordinates of the next space (control_spaces.embed_into) that the control's space holds fixed.
  S2 -> S3: the row sums of W (constant_velocity_exactness), moved by W[k, k] at fixed times: rows k = 0..N-1 when the
  terminal time changes the sample (VE backbones), else k = 0..N-2 (flow: the last row sum is S2's free t_N).
  S3 -> S4: alpha_k (fixed_initial_scale), k = 0..N-1 for flow backbones, 0..N-2 for VE (there S3's free t_N already moves
  alpha_{N-1} together with W[N-1]). At a stationary point of the smaller space dJ/dW[k, k] is the multiplier of row-sum
  constraint k. Normalisation: s = (dJ/de) / rms(dx/de), the change of J per unit RMS change of the final samples along the
  coordinate e (sample-space units); rms(dx/de) = sqrt(mean over samples and elements of (dx/de)^2) by central differences
  (step FD_STEP in the coordinate) on the first n_fd test noises.
- Terminal (S2 controls): the coordinate log sigma_N of the free-endpoint S2 point with the same (a, B) (endpoint.py's S2
  direction: B[N, N-1] absorbs the row sum): dJ/dlog sigma_N, dJ/dsigma_N, dJ/dt_N = -(1 + sigma_N)^2 dJ/dsigma_N, s as above.
- Output variance: across-batch variance (over the n samples, unbiased) of each element, averaged over elements, of the final
  samples and, for image backbones, of the decoded uint8 pixels (0-255); teacher = the same on the refs of the same noises.
- High-frequency energy (image backbones): hf_fraction = share of the 2-D power |FFT|^2 of the mean-subtracted grayscale
  images (0.299 R + 0.587 G + 0.114 B, 0-255) at integer radius r > size / 4 (half Nyquist; r = rint(|f|) in cycles per
  image, the radial bins of final_ours/edm2/termcost/scripts/spectra.py) in the power at r >= 1, pooled over the n images;
  hf_ratio = hf_fraction / the teacher's. Plus spectra.py's 8 geometric bands (radially averaged power, ratio to teacher)
  and the same for the latent (mean-subtracted per channel, channels pooled).
"""
import math
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

import control_spaces
import endpoint
import velocity_form as vform
from backbones import ImageBackbone
from velocity_form import VelocityForm, level

FD_STEP = 1e-3
NBANDS = 8
S1, S2, S3, S4 = control_spaces.SPACES


# ---- control as a space point ---------------------------------------------------------------------------------------------

def as_point(saved: dict, device) -> control_spaces.Space:
    """The float64 space point of a control JSON: a space control (train.py --space) or a tableau control (a, B[, s | tau]),
    which is S2_full_history (fixed endpoint when its JSON says fixed_endpoint: true, as final_ours termcost)."""
    if "space" in saved:
        return control_spaces.restore(saved, torch.float64, device)
    a, B = np.asarray(saved["a"], np.float64), np.asarray(saved["B"], np.float64)
    s = saved.get("s", saved.get("tau"))
    assert s is None or np.allclose(s, a[:-1], rtol=1e-6, atol=0), "a tableau with its own evaluation levels is not a point of S1-S4"
    return control_spaces.S2FullHistory(a, B, torch.float64, device, float(a[-1]) if saved.get("fixed_endpoint") is True else None)


def free_entries(point: control_spaces.Space) -> dict[str, torch.Tensor]:
    """Boolean mask per parameter: the entries that are coordinates of the space (S1 C: history mask, S2 free_B: below the
    sub-diagonal, S3 / S4 W: lower triangle)."""
    masks = {k: torch.ones_like(p, dtype=torch.bool) for k, p in point.params.items()}
    if isinstance(point, control_spaces.S1RestrictedHistory):
        masks["C"] = point.mask > 0
    elif isinstance(point, control_spaces.S2FullHistory):
        masks["free_B"] = point.tab.below > 0
    else:
        masks["W"] = point.tril > 0
    return masks


def coordinates(point: control_spaces.Space) -> list[tuple[str, int, str]]:
    """(parameter, flat index, name) of every free coordinate, in jacobian() column order."""
    out = []
    for k, m in free_entries(point).items():
        for flat, idx in zip(m.reshape(-1).nonzero().flatten().tolist(), m.nonzero().tolist()):
            out.append((k, flat, f"{k}[{','.join(map(str, idx))}]"))
    return out


def detached(vf: VelocityForm) -> VelocityForm:
    """A copy without autograd history (clone: alpha can be the parameter itself, see moved())."""
    return VelocityForm(*(None if v is None else v.detach().clone() for v in (vf.alpha, vf.W, vf.t, vf.tau)))


def flat(vf: VelocityForm) -> torch.Tensor:
    """[alpha (N), W (N*N, row major), t (N+1)]: the coefficient vector of the per-sample gradients."""
    return torch.cat([vf.alpha.reshape(-1), vf.W.reshape(-1), vf.t.reshape(-1)])


def jacobian(point: control_spaces.Space) -> torch.Tensor:
    """d flat(point.velocity()) / d(free coordinates), [N + N^2 + N + 1, P] in float64."""
    vec = flat(point.velocity())
    params, masks = list(point.params.values()), list(free_entries(point).values())
    rows = []
    for o in range(len(vec)):
        gs = torch.autograd.grad(vec[o], params, retain_graph=True, allow_unused=True)
        rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)[m.reshape(-1)] for g, p, m in zip(gs, params, masks)]))
    return torch.stack(rows).double()


@torch.no_grad()
def moved(point: control_spaces.Space, param: str, index: int, h: float) -> VelocityForm:
    """velocity_form of the point with one coordinate moved by h (the point is left unchanged)."""
    p = point.params[param]
    keep = p.detach().clone()
    p.view(-1)[index] += h
    vf = detached(point.velocity())
    p.copy_(keep)
    return vf


# ---- rollouts -------------------------------------------------------------------------------------------------------------

def copies(vf: VelocityForm, m: int) -> list[torch.Tensor]:
    """m per-sample float64 copies of (alpha, W, t), leaves with grad."""
    return [v.detach().double().expand(m, *v.shape).clone().requires_grad_() for v in (vf.alpha, vf.W, vf.t)]


def rollout_copies(backbone, alpha: torch.Tensor, W: torch.Tensor, t: torch.Tensor, z: torch.Tensor, y, grad: bool = False) -> torch.Tensor:
    """velocity_form.generate (grid_coupling) with sample i on its own coefficients alpha[i], W[i], t[i]. Same arithmetic: a
    coefficient is cast to the state dtype where it meets a state, as the float64 0-dim coefficients of velocity_form.rollout."""
    shape = (-1,) + (1,) * (z.dim() - 1)
    c = lambda v: v.to(z.dtype).view(shape)  # noqa: E731
    den = lambda u, sigma: backbone.denoise(u, sigma, y)  # noqa: E731
    x0 = c(1 - t[:, 0]) * z
    x, vs = x0, []
    for k in range(W.shape[1]):
        u, sigma = x / c(t[:, k]), c(level(t[:, k]))
        d = checkpoint(den, u, sigma, use_reentrant=False) if grad else den(u, sigma)
        vs.append((d - x) / c(1 - t[:, k]))
        x = c(alpha[:, k]) * x0
        for j, v in enumerate(vs):
            x = x + c(W[:, k, j]) * v
    return backbone.sample_from(x / c(t[:, -1]), c(level(t[:, -1])))


@torch.no_grad()
def samples(backbone, vf: VelocityForm, noise: torch.Tensor, label, batch: int | None = None) -> torch.Tensor:
    batch = batch or backbone.sample_batch
    return torch.cat([vform.generate(backbone, vf, noise[i:i + batch], None if label is None else label[i:i + batch]) for i in range(0, len(noise), batch)])


def mmd_value(cost, backbone, x: torch.Tensor, bank: torch.Tensor, grad: bool = False):
    """J_mmd of the samples x (fp64 kernel sums); with grad=True also the costate dJ/dfeatures [n, F] (fp64)."""
    f = cost.features(backbone, x).double()
    if not grad:
        with torch.no_grad():
            return float(cost.mmd(f, bank.double()))
    f.requires_grad_()
    J = cost.mmd(f, bank.double())
    return float(J.detach()), torch.autograd.grad(J, f)[0]


def mse_value(x: torch.Tensor, ref: torch.Tensor) -> float:
    return float((x.double() - ref.double()).square().mean())


def per_sample(backbone, vf: VelocityForm, noise, label, ref, objective: str, chunk: int, cost=None, lam=None) -> torch.Tensor:
    """[n, N + N^2 + N + 1] per-sample gradients wrt the sample's own coefficients (module doc), float64."""
    n, out = len(noise), []
    for i in range(0, n, chunk):
        z = noise[i:i + chunk]
        A, Wc, T = copies(vf.to(device=z.device), len(z))
        x = rollout_copies(backbone, A, Wc, T, z, None if label is None else label[i:i + chunk], grad=True)
        if objective == "mse":
            tot = (x.double() - ref[i:i + chunk].double()).flatten(1).square().mean(1).sum()
        else:
            tot = (cost.features(backbone, x, grad=True).double() * lam[i:i + chunk]).sum() * n
        gs = torch.autograd.grad(tot, [A, Wc, T], allow_unused=True)
        out.append(torch.cat([(torch.zeros_like(v) if g is None else g).reshape(len(z), -1) for g, v in zip(gs, (A, Wc, T))], 1).detach())
    return torch.cat(out).double()


@torch.no_grad()
def rms_change(backbone, point, param: str, index: int, noise, label, h: float = FD_STEP, log_linear: bool = False) -> float:
    """sqrt(mean over samples and elements of (dx/de)^2) along one coordinate e of point, central differences with step h.
    log_linear: e = log c with x linear in c (the terminal level: it only enters the last row), so the central difference over
    a large step is exact with divisor 2 sinh(h); used where c is so small that a small step is lost in fp32 samples."""
    plus, minus = moved(point, param, index, h), moved(point, param, index, -h)
    d = samples(backbone, plus, noise, label).double() - samples(backbone, minus, noise, label).double()
    return float((d / (2 * (math.sinh(h) if log_linear else h))).square().mean().sqrt())


# ---- statistics -----------------------------------------------------------------------------------------------------------

def spread(g: np.ndarray) -> dict:
    """The cancellation part of fb_analyze.py spread() (same formulas), per-sample gradients g [n, P]."""
    m, gn = g.mean(0), np.linalg.norm(g, axis=1)
    return dict(n=len(g), norm_of_mean=float(np.linalg.norm(m)), mean_of_norm=float(gn.mean()), ratio=float(np.linalg.norm(m) / gn.mean()),
                var_fraction=float(1 - np.linalg.norm(m) ** 2 / (gn ** 2).mean()), mean=m.tolist(), std=g.std(0).tolist())


def latent_stats(x: torch.Tensor) -> dict:
    """final_ours/edm2/termcost/scripts/latent_stats.py stats(): across-batch and (image-shaped samples) spatial variance."""
    x = x.double()
    out = dict(across_batch_var=float(x.var(0, unbiased=True).mean()))
    if x.dim() >= 4:
        out["spatial_var"] = float(x.flatten(2).var(2, unbiased=True).mean())
    return out


class Spectrum:
    """Pooled 2-D power of mean-subtracted square fields (summed over samples and channels), read out radially."""

    def __init__(self):
        self.power, self.count = None, 0

    def add(self, f: torch.Tensor) -> None:
        f = f.double()
        f = f - f.mean(dim=(-2, -1), keepdim=True)
        p = torch.fft.fft2(f).abs().square().reshape(-1, *f.shape[-2:]).sum(0)
        self.power = p if self.power is None else self.power + p
        self.count += f[..., 0, 0].numel()

    def result(self) -> dict:
        size = self.power.shape[-1]
        fr = torch.fft.fftfreq(size, device=self.power.device, dtype=torch.float64) * size
        r = torch.sqrt(fr[:, None] ** 2 + fr[None] ** 2).round().long().flatten()
        p = self.power.flatten()
        cut = size // 4
        radial_sum = torch.bincount(r, weights=p)
        radial_mean = radial_sum / torch.bincount(r).double() / self.count
        edges = np.geomspace(1, size // 2, NBANDS + 1)
        rr = np.arange(len(radial_mean))
        rm = radial_mean.cpu().numpy()
        bands = [float(rm[(rr >= lo) & ((rr < hi) if i < NBANDS - 1 else (rr <= hi))].mean()) for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]))]
        return dict(size=size, cutoff_radius=cut, hf_fraction=float(p[r > cut].sum() / p[r >= 1].sum()), band_edges=edges.tolist(), band_power=bands)


class Accumulator:
    """Running across-batch variance per element (pixels) and the spectra of one sample set."""

    def __init__(self):
        self.n, self.s1, self.s2, self.image, self.latent = 0, 0, 0, Spectrum(), Spectrum()

    def add(self, pixels: torch.Tensor, latent: torch.Tensor) -> None:
        p = pixels.double()
        self.n += len(p)
        self.s1, self.s2 = self.s1 + p.sum(0), self.s2 + p.square().sum(0)
        self.image.add(0.299 * p[:, 0] + 0.587 * p[:, 1] + 0.114 * p[:, 2])
        self.latent.add(latent)

    def result(self) -> dict:
        var = (self.s2 - self.s1 ** 2 / self.n) / (self.n - 1)
        return dict(pixel_across_batch_var=float(var.mean()), image_spectrum=self.image.result(), latent_spectrum=self.latent.result())


@torch.no_grad()
def image_stats(backbone, x: torch.Tensor, ref: torch.Tensor) -> dict:
    """Pixel variance and spectra of the samples and of the teacher refs (decoded the same way), and their ratios."""
    acc = {k: Accumulator() for k in ("sampler", "teacher")}
    for i in range(0, len(x), backbone.sample_batch):
        for k, v in (("sampler", x), ("teacher", ref)):
            part = v[i:i + backbone.sample_batch]
            acc[k].add(backbone.pixels(part), part)
    out = {k: a.result() for k, a in acc.items()}
    s, t = out["sampler"], out["teacher"]
    out["ratio"] = dict(pixel_across_batch_var=s["pixel_across_batch_var"] / t["pixel_across_batch_var"],
                        image_hf=s["image_spectrum"]["hf_fraction"] / t["image_spectrum"]["hf_fraction"],
                        latent_hf=s["latent_spectrum"]["hf_fraction"] / t["latent_spectrum"]["hf_fraction"],
                        image_bands=[a / b for a, b in zip(s["image_spectrum"]["band_power"], t["image_spectrum"]["band_power"])],
                        latent_bands=[a / b for a, b in zip(s["latent_spectrum"]["band_power"], t["latent_spectrum"]["band_power"])])
    return out


# ---- relaxation directions ------------------------------------------------------------------------------------------------

def excluded(point: control_spaces.Space, backbone) -> tuple[str, list[tuple[str, int, str]]] | None:
    """(next space, [(parameter, flat index, label)]) of the coordinates the next space frees (module doc); None for S1 / S4."""
    if point.name not in (S2, S3):
        return None
    n, ve = point.velocity().n, control_spaces.terminal_changes_output(backbone)
    if point.name == S2:
        return S3, [("W", k * n + k, f"row_sum[{k}] (W[{k},{k}])") for k in range(n if ve else n - 1)]
    return S4, [("alpha", k, f"alpha[{k}]") for k in range(n - 1 if ve else n)]


def directional(G: dict[str, torch.Tensor], Jac: torch.Tensor, col: int, rms: float) -> dict:
    """dJ/de (mean of the per-sample gradients through the Jacobian column col) and s = dJ/de / rms, per objective."""
    out = {}
    for obj, g in G.items():
        d = float(g.mean(0) @ Jac[:, col])
        out[obj] = dict(dJ=d, per_rms=d / rms if rms > 0 else None)
    return out


# ---- the whole measurement ------------------------------------------------------------------------------------------------

def analyze(backbone, saved: dict, n: int = 1000, n_fd: int = 256, chunk: int | None = None, split: str = "test", endpoint_n: int = 256) -> dict:
    """All measurements of one control (module doc) as a JSON-ready dict."""
    clock, times = time.time(), {}
    endpoint.strict(backbone)
    dev, chunk = backbone.device, chunk or backbone.train_batch
    point = as_point(saved, dev)
    vf = detached(point.velocity())
    data = backbone.split(split)
    assert n <= len(data["noise"]), f"{split} has {len(data['noise'])} noises"
    noise, ref = data["noise"][:n], data["ref"][:n]
    label = None if data["label"] is None else data["label"][:n]
    cost, bank = backbone.cost(), torch.load(backbone.data / "bank.pt").to(dev).double()  # one fp64 tensor: PointCost caches its self-term by identity
    df = point.denoiser()
    out = dict(space=point.name, constants=point.constants(), n=n, split=f"{split}[:{n}]", n_fd=n_fd, fd_step=FD_STEP,
               control_forms=dict(velocity_form=dict(alpha=vf.alpha.tolist(), W=vf.W.tolist(), t=vf.t.tolist()),
                                  denoiser_form=dict(a=df.a.detach().tolist(), B=df.B.detach().tolist()),
                                  sigma_N=float(level(vf.t[-1])), t_N=float(vf.t[-1])))

    x = samples(backbone, vf, noise, label)
    J_mmd, lam = mmd_value(cost, backbone, x, bank, grad=True)
    out["heldout"] = dict(mmd=J_mmd, mse=mse_value(x, ref))
    out["output_stats"] = dict(sampler=latent_stats(x), teacher=latent_stats(ref))
    out["output_stats"]["ratio"] = {k: v / out["output_stats"]["teacher"][k] for k, v in out["output_stats"]["sampler"].items()}
    out["output_stats"]["paired_rmse"] = out["heldout"]["mse"] ** 0.5
    if isinstance(backbone, ImageBackbone):
        out["image_stats"] = image_stats(backbone, x, ref)
    times["values"] = time.time() - clock

    G = dict(mse=per_sample(backbone, vf, noise, label, ref, "mse", chunk), mmd=per_sample(backbone, vf, noise, label, ref, "mmd", chunk, cost, lam))
    times["per_sample"] = time.time() - clock

    coords, Jac = coordinates(point), jacobian(point)
    names = [c[2] for c in coords]
    cancel = {}
    for obj, g in G.items():
        gt = (g @ Jac).cpu().numpy()
        groups = {k: spread(gt[:, [i for i, c in enumerate(coords) if c[0] == k]]) for k in point.params}
        cancel[obj] = dict(all=spread(gt), groups=groups)
    out["cancellation"] = dict(coordinates=names, **cancel)

    ex = excluded(point, backbone)
    if ex is not None:
        nxt_name, freed = ex
        nxt = control_spaces.embed_into(point, nxt_name, backbone)
        Jn, cn = jacobian(nxt), coordinates(nxt)
        col = {(p, i): k for k, (p, i, _) in enumerate(cn)}
        rows = []
        for p, i, lab in freed:
            rms = rms_change(backbone, nxt, p, i, noise[:n_fd], None if label is None else label[:n_fd])
            rows.append(dict(direction=lab, coordinate=cn[col[(p, i)]][2], rms_change=rms, **directional(G, Jn, col[(p, i)], rms)))
        ok = {obj: [r[obj]["per_rms"] for r in rows if r[obj]["per_rms"] is not None] for obj in G}
        agg = {obj: dict(l2_per_rms=float(np.sqrt(sum(v ** 2 for v in ok[obj]))), max_abs_per_rms=max(map(abs, ok[obj]), default=None)) for obj in G}
        out["excluded"] = dict(relaxation=f"{point.name} -> {nxt_name}", embed_max_abs_diff=float((flat(nxt.velocity()) - flat(point.velocity())).abs().max()),
                               directions=rows, aggregate=agg, next_coordinates=[c[2] for c in cn],
                               next_gradient={obj: (g.mean(0) @ Jn).tolist() for obj, g in G.items()})
        times["excluded"] = time.time() - clock

    if point.name == S2:
        free = control_spaces.S2FullHistory(df.a.detach(), df.B.detach(), torch.float64, dev, None)
        Jf, cf = jacobian(free), coordinates(free)
        k = next(j for j, c in enumerate(cf) if c[0] == "log_a" and c[1] == len(free.params["log_a"]) - 1)
        rms = rms_change(backbone, free, "log_a", cf[k][1], noise[:n_fd], None if label is None else label[:n_fd], h=1.0, log_linear=True)
        sig = float(df.a[-1])
        term = dict(sigma_N=sig, t_N=1 / (1 + sig), fixed_endpoint="fixed_endpoint" in point.constants(), rms_change_log_sigma_N=rms,
                    free_point_max_abs_diff=float((flat(free.velocity()) - flat(point.velocity())).abs().max()))
        for obj, d in directional(G, Jf, k, rms).items():
            ds = d["dJ"] / sig
            term[obj] = dict(dJ_dlog_sigma_N=d["dJ"], dJ_dsigma_N=ds, dJ_dt_N=-(1 + sig) ** 2 * ds, per_rms=d["per_rms"])
        if term["fixed_endpoint"]:
            term["endpoint_sensitivity"] = endpoint.sensitivity(backbone, saved, endpoint_n, chunk)
        out["terminal"] = term
        times["terminal"] = time.time() - clock
    out["seconds"] = {k: round(v) for k, v in times.items()}
    out["definitions"] = __doc__
    return out
