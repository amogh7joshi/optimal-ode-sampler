"""Endpoint sensitivity of the held-out MMD objective at a control's terminal level sigma_N = a_N (t_N = 1 / (1 + sigma_N)).

J = the training objective's MMD (backbone.cost() features and kernel, the bank of backbone.data) of the samples of the first
n test-split noises, kernel sums in fp64, networks in fp32 with TF32 off (strict()). The sampler is the control's
denoiser_form tableau u_k = a_k z + sum_j B[k, j] D_j, D_j = D(u_j, s_j), sample = backbone.sample_from(u_N, a_N) (the
final_ours sigmaN.py tab_rollout for EDM2). No network call depends on a_N, so moving a_N changes only the last update.
Directions for a unit change of a_N, each a change dB of the last row B[N] (all three are linear in a_N):
- S2: the S2_full_history coordinate (log a_N with free_B fixed; what the free arm moves). The sub-diagonal weight
  B[N, N-1] = 1 - a_N / a_0 - sum(free_B[N]) absorbs the row-sum change: dB[N, N-1] = -1 / a_0 (sigmaN.py dJ_daN_c1_reduced).
- row_unchanged: dB = 0 (sigmaN.py dJ_daN_B_row_unchanged).
- row_scaled: B[N] scaled by (1 - a_N / a_0) / s0, s0 = sum(B[N]): dB = -B[N] / (a_0 s0) (sigmaN.py dJ_daN_B_row_scaled).
dJ/dt_N = -(1 + sigma_N)^2 dJ/dsigma_N.
Eq. 28 identity: dJ/dt_N = -<p_N, dX_N/dt_N>, summed over the samples, with the costate p_N = -dJ/dX_N (the paper's sign
convention p_N = -dK/dX_N; X_N the final sample) and dX_N/dt_N the explicit derivative of the last update with the network
outputs D_j held (forward-mode jvp of sample_from(u_N + e du, a_N + e), du = z + sum_j dB_j D_j).
"""
import numpy as np
import torch

import control_spaces
import tableau

DIRECTIONS = ("S2", "row_unchanged", "row_scaled")


def strict(backbone) -> None:
    """fp32 networks (EDM2 use_fp16 off) and no TF32 anywhere."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    backbone.amp = False  # backbones.speedup's bf16 autocast off (SDPA / compile stay: same fp32 math)
    for value in vars(backbone).values():
        if isinstance(value, torch.nn.Module):
            for m in value.modules():
                if hasattr(m, "use_fp16"):
                    m.use_fp16 = False


def control_tableau(saved: dict, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(a [N+1], B [N+1, N], s [N]) in float64 of a space control (S1 / S2: s = a[:N]) or a tableau control (s, or tau, or a[:N])."""
    if "space" in saved:
        assert saved["space"] in ("S1_restricted_history", "S2_full_history"), "the S2 endpoint direction needs an S1 / S2 control"
        d = control_spaces.restore(saved, torch.float64, device).denoiser()
        a, B = d.a.detach().to(device), d.B.detach().to(device)
        return a, B, a[:-1].clone()
    f = lambda k: torch.tensor(np.asarray(saved[k], np.float64), dtype=torch.float64, device=device)
    a, B = f("a"), f("B")
    s = f("s") if "s" in saved else f("tau") if "tau" in saved else a[:-1].clone()
    return a, B, s


def directions(a: torch.Tensor, B: torch.Tensor) -> dict[str, torch.Tensor]:
    """dB[N] per unit change of a_N for each direction (module doc)."""
    a0, s2 = a[0], torch.zeros_like(B[-1])
    s2[-1] = -1 / a0
    return dict(S2=s2, row_unchanged=torch.zeros_like(B[-1]), row_scaled=-B[-1] / (a0 * B[-1].sum()))


def moved(a: torch.Tensor, B: torch.Tensor, dB: torch.Tensor, a_n: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The tableau with a_N moved to a_n along the direction dB."""
    a2, B2 = a.clone(), B.clone()
    a2[-1] = a_n
    B2[-1] = B[-1] + (a_n - a[-1]) * dB
    return a2, B2


class Objective:
    """Held-out J of a tableau on the first n test noises; value(), gradients() and the Eq. 28 terms."""

    def __init__(self, backbone, n: int, split: str = "test", lo: int = 0):
        data = backbone.split(split)
        assert lo + n <= len(data["noise"]), f"{split} has {len(data['noise'])} noises"
        self.backbone, self.n, self.cost = backbone, n, backbone.cost()
        self.noise = data["noise"][lo:lo + n]
        self.label = None if data["label"] is None else data["label"][lo:lo + n]
        self.bank = torch.load(backbone.data / "bank.pt").to(backbone.device).double()

    def batches(self, size: int):
        for i in range(0, self.n, size):
            yield i, self.noise[i:i + size], None if self.label is None else self.label[i:i + size]

    def sample(self, a, B, s, z, y, grad: bool = False, record: list | None = None) -> torch.Tensor:
        """Final samples; record collects the stage outputs D_j of the forward pass."""
        bb = self.backbone

        def denoise(u, level):
            d = bb.denoise(u, level, y)
            if record is not None:
                record.append(d)
            return d

        return bb.sample_from(tableau.rollout(denoise, z, a, B, grad, s), a[-1])

    @torch.no_grad()
    def features(self, a, B, s) -> torch.Tensor:
        return torch.cat([self.cost.features(self.backbone, self.sample(a, B, s, z, y)) for _, z, y in self.batches(self.backbone.sample_batch)])

    def value(self, a, B, s) -> float:
        with torch.no_grad():
            return float(self.cost.mmd(self.features(a, B, s).double(), self.bank))

    def gradients(self, a, B, s, chunk: int = 16) -> dict:
        """J, dJ/da, dJ/dB (autograd through the rollout, decode and features) and, per direction, sum_i <dJ/dX_i, dX_i/da_N>
        (the explicit derivative of the last update). Features of all samples first (no grad) give dJ/dfeatures; then each
        chunk is recomputed with grad: dJ/dX by backward through the features, dJ/d(a, B) by backward through the rollout."""
        f = self.features(a, B, s).double().requires_grad_()
        J = self.cost.mmd(f, self.bank)
        g, = torch.autograd.grad(J, f)
        a_, B_ = a.detach().clone().requires_grad_(), B.detach().clone().requires_grad_()
        ga, gB = torch.zeros_like(a), torch.zeros_like(B)
        dirs, n = directions(a, B), B.shape[1]
        explicit = {k: 0.0 for k in dirs}
        for i, z, y in self.batches(chunk):
            rec = []
            x = self.sample(a_, B_, s, z, y, grad=True, record=rec)
            xd = x.detach().requires_grad_()
            fc = self.cost.features(self.backbone, xd, grad=True)
            gx, = torch.autograd.grad(fc, xd, grad_outputs=g[i:i + len(z)].to(fc.dtype))
            da, dB = torch.autograd.grad(x, [a_, B_], grad_outputs=gx, allow_unused=True)
            ga += 0 if da is None else da.double()
            gB += 0 if dB is None else dB.double()
            D = [d.detach().double() for d in rec[:n]]
            u = (a[-1] * z.double() + sum(B[-1, j] * D[j] for j in range(n))).detach()
            for k, db in dirs.items():
                du = z.double() + sum(db[j] * D[j] for j in range(n))
                _, dx = torch.func.jvp(lambda e: self.backbone.sample_from(u + e * du, a[-1] + e), (a.new_zeros(()),), (a.new_ones(()),))
                explicit[k] += float((gx.double() * dx).sum())
        return dict(J=float(J.detach()), dJ_da=ga, dJ_dB=gB, explicit=explicit)


def sensitivity(backbone, saved: dict, n: int = 256, chunk: int = 16, fd_steps: tuple[float, ...] = (), split: str = "test", batch_size: int = 0) -> dict:
    """dJ/dsigma_N and dJ/dt_N at the control's endpoint in the three directions, the Eq. 28 identity, and optional central
    finite differences of J along the S2 direction in log sigma_N (steps h: a_N e^{+-h})."""
    strict(backbone)
    obj = Objective(backbone, n, split)
    a, B, s = control_tableau(saved, backbone.device)
    r = obj.gradients(a, B, s, chunk)
    sig = float(a[-1])
    dt = -(1 + sig) ** 2  # dsigma / dt
    out = dict(sigma_N=sig, t_N=1 / (1 + sig), a0=float(a[0]), n=n, split=f"{split}[:{n}]", J=r["J"])
    for k, db in directions(a, B).items():
        d = float(r["dJ_da"][-1] + (r["dJ_dB"][-1] * db).sum())
        e = r["explicit"][k]
        out[k] = dict(dJ_dsigma_N=d, dJ_dt_N=d * dt, dJ_dlog_sigma_N=d * sig,
                      eq28_dJ_dt_N=e * dt, eq28_rel_diff=abs(e - d) / max(abs(d), 1e-300))
    out["dJ_da"], out["dJ_dB_N_row"] = r["dJ_da"].tolist(), r["dJ_dB"][-1].tolist()
    if fd_steps:
        out["fd_S2"] = []
        db = directions(a, B)["S2"]
        for h in fd_steps:
            jp, jm = (obj.value(*moved(a, B, db, sig * np.exp(sgn * h)), s) for sgn in (1, -1))
            fd = (jp - jm) / (sig * (np.exp(h) - np.exp(-h)))
            out["fd_S2"].append(dict(h_log_sigma=h, J_plus=jp, J_minus=jm, fd_dJ_dsigma_N=fd, rel_err=abs(fd - out["S2"]["dJ_dsigma_N"]) / max(abs(out["S2"]["dJ_dsigma_N"]), 1e-300)))
    if batch_size:  # J_b = the objective on each disjoint batch of batch_size of the same test[:n] (the S2 direction as above)
        k, per = n // batch_size, []
        for b in range(k):
            rb = Objective(backbone, batch_size, split, b * batch_size).gradients(a, B, s, min(chunk, batch_size))
            d = float(rb["dJ_da"][-1] + (rb["dJ_dB"][-1] * directions(a, B)["S2"]).sum())
            per.append(dict(J=rb["J"], dJ_dsigma_N=d, dJ_dt_N=d * dt))
        v = np.array([p["dJ_dt_N"] for p in per])
        out["batch"] = dict(batch_size=batch_size, k=k, used=f"test[:{k * batch_size}] in {k} disjoint batches (a remainder < batch_size is dropped)",
                            per_batch=per, dJ_dt_N_mean=float(v.mean()), dJ_dt_N_std=float(v.std(ddof=1)) if k > 1 else None,
                            dJ_dt_N_se=float(v.std(ddof=1) / np.sqrt(k)) if k > 1 else None)
    out["note"] = ("autograd; fp32 networks with TF32 off, fp64 tableau coefficients and kernel sums. S2: B[N, N-1] absorbs the "
                   "row-sum change (the S2_full_history coordinate); dJ_dt_N = -(1 + sigma_N)^2 dJ_dsigma_N; eq28_dJ_dt_N = "
                   "-<p_N, dX_N/dt_N> with p_N = -dJ/dX_N (autograd) and the explicit dX_N/dt_N (jvp, network outputs held)")
    return out


# Reference truncation (experiment B): an accurate solver stopped at the level sigma, no learning.
HEUN_STEPS, EULER_STEPS, ON_GRID = 64, 250, 1e-5


def is_flow(backbone) -> bool:
    """Flow backbones are referenced by Euler on uniform t, diffusion backbones by Heun on the rho-7 grid."""
    return type(backbone).__name__ == "LatentFlow" or getattr(backbone, "kind", None) == "flow"


def stop_index(levels: list[float], sigma: float) -> int:
    """Last grid state whose level is >= sigma (relative tolerance ON_GRID)."""
    return max(i for i, l in enumerate(levels) if l >= sigma * (1 - ON_GRID))


def on_grid(level: float, sigma: float) -> bool:
    return abs(level - sigma) <= sigma * ON_GRID


@torch.no_grad()
def heun_truncated(backbone, z: torch.Tensor, y, sigmas, steps: int = HEUN_STEPS) -> dict:
    """final_ours/edm2/sigmaN trunc_batch on any diffusion backbone: Heun on the steps-step rho-7 grid of backbone.grid (last
    step to 0 Euler; 2 * steps - 1 NFE in full), stopped at each sigma: an on-grid sigma reuses the grid state, else the
    last grid state t_m >= sigma takes one Heun step to sigma. Returns {sigma: (x at sigma, D(x; sigma), NFE of x)}; the
    arithmetic and float32 grid are those of trunc_batch (and of the teacher refs)."""
    t = torch.cat([torch.tensor(backbone.grid(steps - 1), dtype=torch.float32), torch.zeros(1)]).to(z.device)
    den = lambda x, s: backbone.denoise(x, s, y)
    stops = {s: stop_index([float(v) for v in t[:steps]], s) for s in sigmas}
    out, x, last = {}, z * t[0], max(stops.values())
    for i in range(last + 1):
        dx = den(x, t[i])
        for s, m in stops.items():
            if m != i:
                continue
            if on_grid(float(t[i]), s):
                out[s] = (x.clone(), dx.clone(), 2 * i)
            else:
                st = torch.tensor(s, dtype=torch.float32, device=z.device)
                d_cur = (x - dx) / t[i]
                xe = x + (st - t[i]) * d_cur
                xs = x + (st - t[i]) * (0.5 * d_cur + 0.5 * (xe - den(xe, st)) / st)
                out[s] = (xs, den(xs, st), 2 * i + 2)
        if i == last:
            break
        d_cur = (x - dx) / t[i]
        xn = x + (t[i + 1] - t[i]) * d_cur
        x = x + (t[i + 1] - t[i]) * (0.5 * d_cur + 0.5 * (xn - den(xn, t[i + 1])) / t[i + 1])
    return out


@torch.no_grad()
def euler_truncated(backbone, z: torch.Tensor, y, sigmas, steps: int = EULER_STEPS) -> dict:
    """The paper's Euler-250 gate (sit_xl2 gen_arm euler_N250 / sit_common.multistep: x_0 = z at t_0 = 0, t_i = i / steps,
    x_{i+1} = x_i + (t_{i+1} - t_i) v(x_i, t_i)) stopped at each sigma (t = 1 / (1 + sigma)) as heun_truncated: an on-grid
    level reuses the grid state, else one Euler step from the last grid state with level >= sigma. D(x; sigma) = x + (1 - t)
    v(x, t). Returns {sigma: (x at sigma, D(x; sigma), NFE of x)}; the states are flow states x_t, the model's sample space."""
    tg = [i / steps for i in range(steps + 1)]
    levels = [float("inf")] + [(1 - t) / t for t in tg[1:]]
    vel = lambda x, t: backbone.velocity(x, torch.tensor(t, dtype=torch.float32, device=z.device), y)
    stops = {s: stop_index(levels, s) for s in sigmas}
    out, x, last = {}, z.clone(), max(stops.values())
    for i in range(last + 1):
        v = vel(x, tg[i]) if tg[i] < 1 else None
        for s, m in stops.items():
            if m != i:
                continue
            if on_grid(levels[i], s):
                out[s] = (x.clone(), x if v is None else x + (1 - tg[i]) * v, i)
            else:
                ts = 1 / (1 + s)
                xs = x + (ts - tg[i]) * v
                out[s] = (xs, xs + (1 - ts) * vel(xs, ts), i + 1)
        if i == last:
            break
        x = x + (tg[i + 1] - tg[i]) * v
    return out


def truncated(backbone, z: torch.Tensor, y, sigmas) -> dict:
    return (euler_truncated if is_flow(backbone) else heun_truncated)(backbone, z, y, sigmas)


def reference_solver(backbone) -> dict:
    """Description of the reference solver of truncated() (fixed across the sweep)."""
    if is_flow(backbone):
        return dict(solver="Euler", steps=EULER_STEPS, grid="uniform t_i = i / 250, t_0 = 0 (x_0 = z), t_250 = 1", nfe_full=EULER_STEPS,
                    stop="on-grid sigma reuses the grid state, else one Euler step from the last grid state with level >= sigma")
    return dict(solver="Heun", steps=HEUN_STEPS, grid=f"rho-7 on [{backbone.a_end}, {backbone.a0}] (63 intervals) then 0, float32", nfe_full=2 * HEUN_STEPS - 1,
                stop="on-grid sigma reuses the grid state, else one Heun step from the last grid state >= sigma (final_ours/edm2/sigmaN trunc_batch)")
