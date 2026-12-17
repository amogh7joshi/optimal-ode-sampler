"""Operator-valued relaxation of a scalar few-step sampler: first-order certificates (diagnose) and their held-out test (validate).

Relaxed update (velocity_form.py), sources s = (x_0, v_0, .., v_k) of state x_{k+1}:

    x_{k+1} = alpha_k x_0 + sum_j W[k, j] v_j  +  sum_m eta_{k,m} P_m x_0  +  sum_{j <= k} sum_m gamma_{k,j,m} P_m v_j.

At gamma = eta = 0 this is the control itself (same network calls, same samples). x_{k+1} enters the rest of the rollout only
through v_{k+1} (and the sample, k + 1 = N): later states are rebuilt from x_0 and the v's. With lam_{k+1} = dJ/dx_{k+1}, the
total adjoint (all downstream dependencies), dJ/dgamma_{k,j,m} = E[lam_{k+1}^T P_m s_j] = <P_m, G_{k,j}>_F, G_{k,j} = E[lam_{k+1} s_j^T].
A zero tensor ("tap") is added to every x_{k+1}; one backward gives every lam_{k+1} per sample, and every family below is a
projection of the per-sample pairs (lam_{k+1}, s_j), computed afterwards. The scalar family is the BNS coordinate:
<lam_{k+1}, v_j> = dJ/dW[k, j] and <lam_{k+1}, x_0> = dJ/dalpha_k (checked against the per-sample coefficient gradients).

Per-sample gradients and objectives as src/analysis.py: J_mse = mean over samples and elements of (x - ref)^2; J_mmd = the backbone's
training cost against its bank with the costate over all n samples (g_i = n J_i^T lam_i), so mean_i g_i = dJ/dtheta for both.

Families (Frobenius-orthonormal bases of operator subspaces S of R^{d x d}; image samples [C, H, W] with H = W, circular boundary):
  scalar               I / sqrt(d)                                           1          (BNS: scalar-linear integration)
  channel_diag         e_c e_c^T (x) I / sqrt(HW)                            C
  channel_mix          e_c e_c'^T (x) I / sqrt(HW)                           C^2        (1x1 convolution)
  depthwise_conv<k>    e_c e_c^T (x) shift_delta / sqrt(HW), |delta| <= k//2  C k^2
  conv<k>              e_c e_c'^T (x) shift_delta / sqrt(HW)                  C^2 k^2    (k x k convolution, k = 3, 5, 7)
  circulant_depthwise  all shifts, channel-diagonal                          C HW
  circulant            all shifts, channel-mixing: every translation-equivariant linear operator   C^2 HW
  ring / band          I_C (x) P_r / sqrt(C |r|): P_r projects on the 2-D frequencies of integer radius r (ring) or of a
                       radius band (band)                                    R / Bn     (frequency-dependent integration)
  ring_channel / band_channel   e_c e_c^T (x) P_r / sqrt(|r|)                C R / C Bn
  ring_mix / band_mix           e_c e_c'^T (x) P_r / sqrt(|r|)               C^2 R / C^2 Bn (isotropic, channel-mixing)
  spatial              I_C (x) e_p e_p^T / sqrt(C)                           HW         (per-pixel step size)
  elementwise          e_i e_i^T                                             d          (per-element step size)
  dense                R^{d x d}                                             d^2
Vector samples (2-D toys): scalar, elementwise (coordinate-diagonal), dense. Nesting: scalar < channel_diag < channel_mix < conv3 <
conv5 < conv7 < circulant < dense; scalar < ring < ring_channel < ring_mix < circulant; band < ring; scalar < spatial < elementwise
< dense; channel_diag < depthwise_conv<k> < circulant_depthwise < circulant.

Statistics, per objective, family and pair (k, source), on per-sample coordinates a_i = (<lam_i, P_m s_i>)_m, i = 1..n:
  U      = sum_{i != l} a_i . a_l / (n (n - 1)): unbiased for ||Pi_S G||_F^2 (the squared steepest-descent rate per unit Frobenius
           step inside S; the per-sample noise i = l is left out). Can be negative when the signal is below the noise.
  naive  = ||mean_i a_i||^2 (includes the noise floor m2 / n);  m2 = mean_i ||a_i||^2.
  U_se   : delete-one-fold jackknife standard error of U (K folds); z = U / U_se.
  folds  : the n samples in K contiguous folds; U within each fold (mean, standard error), the cross-fold estimate
           sum_{f != g} m_f . m_g / (K (K - 1)) of the fold means m_f, and the mean pairwise cosine of the fold means (direction
           consistency across independent batches; the MMD costate is computed once over all n).
  dense uses the Gram identity sum_{i,l} (lam_i . lam_l)(s_i . s_l); vector samples with d^2 <= 4096 use the outer products.
Totals over pairs (all, x_0 sources, v sources) add the pair blocks (the full relaxation's gradient is their concatenation).
Beyond-scalar energy of a family = U(family) - U(scalar): the part of the descent no scalar coefficient can reach (S contains I).
Two geometries. certificates: Frobenius (unit ||delta B||_F; favours low-rank operators: a unit Frobenius step of the identity moves
the state 1/sqrt(d) as much as one of a rank-1 projector). certificates_state: the state-change metric (StateMetric), steepest
rate per unit RMS change of the perturbed state x_{k+1}, M_mn = E[<P_m s, P_n s>], summed over pairs (a norm on the stacked
perturbation; it ignores cross terms between sources of the same state); no 1/sqrt(d) handicap for the scalar family, and
sqrt(U_state) / J = relative decrease of J per unit RMS state change. ring_profile_state: per spatial-frequency ring.
Own space: the per-sample coefficient gradients through point's Jacobian (src/analysis.py), same statistics: the in-space residual.

validate(): the direction -mean_i a_i of a family (all pairs, unit total Frobenius norm, estimated on the diagnose split) applied
as  x_{k+1} += eps * D_{k,s}(s)  on held-out noises; J_mse and J_mmd measured for eps on a grid chosen from the predicted slope,
with the RMS change of the samples (rms_sample_change) so gains compare across families per unit output change.
"""
import math
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

import analysis
import endpoint
from velocity_form import VelocityForm, level

CONV_SIZES = (3, 5, 7)
FOLDS = 10
GRAM_DIM = 4096  # vector samples with d^2 <= GRAM_DIM: dense family on explicit outer products; else the Gram identity
SMALL = ("channel_mix", "conv3", "ring_mix", "band_mix", "ring", "spatial")  # families whose mean coordinates and per-coordinate U are saved
OBJECTIVES = ("mse", "mmd")


# ---- operator families ----------------------------------------------------------------------------------------------------

def signed(i: torch.Tensor, n: int) -> torch.Tensor:
    """Index on a circular axis of length n as a signed offset in [-n/2, n/2)."""
    return (i + n // 2) % n - n // 2


class Families:
    """Per-sample coordinates of every family for a batch of (lam, s), and the operators of given coordinates."""

    def __init__(self, shape: tuple[int, ...], device):
        self.shape, self.device, self.d = tuple(shape), device, int(np.prod(shape))
        self.image = len(shape) == 3 and shape[1] == shape[2]
        self.masks: dict[str, tuple[str, torch.Tensor]] = {}  # family -> (base array, mask over the base shape)
        if not self.image:
            self.bases = dict(scalar=(1,), elem=self.shape)
            self.masks = dict(scalar=("scalar", None), elementwise=("elem", None))
            self.outer = self.d ** 2 <= GRAM_DIM
            if self.outer:
                self.bases["outer"] = (self.d, self.d)
                self.masks["dense"] = ("outer", None)
            return
        C, H, _ = shape
        self.C, self.H = C, H
        f = torch.fft.fftfreq(H, device=device, dtype=torch.float64) * H
        radius = torch.sqrt(f[:, None] ** 2 + f[None] ** 2).round().long()  # integer radius in cycles per image
        self.ring = radius
        self.R = int(radius.max()) + 1
        self.ring_size = torch.bincount(radius.flatten(), minlength=self.R).double()
        edges = np.unique(np.round(np.geomspace(1, self.R, 7)).astype(int))  # DC alone, then roughly geometric radius bands
        self.band_edges = [0, 1] + [int(e) for e in edges[1:-1]] + [self.R]
        band_of_ring = torch.tensor(np.searchsorted(self.band_edges, np.arange(self.R), side="right") - 1, device=device)
        self.band = band_of_ring[radius]
        self.Bn = len(self.band_edges) - 1
        self.band_size = torch.bincount(self.band.flatten(), minlength=self.Bn).double()
        self.bases = dict(scalar=(1,), shift=(C, C, H, H), ring_mix=(C, C, self.R), ring=(self.R,), band_mix=(C, C, self.Bn),
                          band=(self.Bn,), elem=self.shape, spatial=(H, H))
        diag = torch.eye(C, dtype=torch.bool, device=device)
        dy, dx = signed(torch.arange(H, device=device), H)[:, None], signed(torch.arange(H, device=device), H)[None]
        reach = torch.maximum(dy.abs(), dx.abs())
        full = torch.ones(C, C, H, H, dtype=torch.bool, device=device)
        self.masks = dict(scalar=("scalar", None),
                          channel_diag=("shift", diag[:, :, None, None] & (reach == 0)),
                          channel_mix=("shift", full & (reach == 0)))
        for k in CONV_SIZES:
            self.masks[f"depthwise_conv{k}"] = ("shift", diag[:, :, None, None] & (reach <= k // 2))
            self.masks[f"conv{k}"] = ("shift", full & (reach <= k // 2))
        self.masks.update(circulant_depthwise=("shift", diag[:, :, None, None].expand(C, C, H, H)), circulant=("shift", None),
                          band=("band", None), band_channel=("band_mix", diag[:, :, None].expand(C, C, self.Bn)), band_mix=("band_mix", None),
                          ring=("ring", None), ring_channel=("ring_mix", diag[:, :, None].expand(C, C, self.R)), ring_mix=("ring_mix", None),
                          spatial=("spatial", None), elementwise=("elem", None))
        self.outer = False

    @property
    def names(self) -> list[str]:
        return list(self.masks) + ([] if self.outer else ["dense"])

    def dim(self, name: str) -> int:
        if name == "dense":
            return self.d ** 2
        base, mask = self.masks[name]
        return int(np.prod(self.bases[base])) if mask is None else int(mask.sum())

    def coordinates(self, lam: torch.Tensor, s: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-sample coordinates of every base array, [b, *base shape] in float64."""
        lam, s = lam.double(), s.double()
        b = len(lam)
        if not self.image:
            out = dict(scalar=(lam * s).flatten(1).sum(1, keepdim=True) / math.sqrt(self.d), elem=lam * s)
            if self.outer:
                out["outer"] = lam.flatten(1)[:, :, None] * s.flatten(1)[:, None, :]
            return out
        C, H = self.C, self.H
        L, S = torch.fft.fft2(lam), torch.fft.fft2(s)
        X = L.conj()[:, :, None] * S[:, None, :]  # [b, C, C, H, H] cross-spectrum
        shift = torch.fft.ifft2(X).real / H  # sum_p lam_c(p) s_c'(p + delta) / sqrt(HW)
        Xr = X.real.reshape(b, C, C, H * H) / (H * H)  # per-frequency share of <lam_c, s_c'> (Parseval)
        ring = torch.zeros(b, C, C, self.R, dtype=torch.float64, device=lam.device).index_add_(3, self.ring.flatten(), Xr)
        band = torch.zeros(b, C, C, self.Bn, dtype=torch.float64, device=lam.device).index_add_(3, self.band.flatten(), Xr)
        ring_trace, band_trace = ring.diagonal(dim1=1, dim2=2).sum(-1), band.diagonal(dim1=1, dim2=2).sum(-1)
        elem = lam * s
        return dict(scalar=shift.diagonal(dim1=1, dim2=2)[:, 0, 0].sum(-1, keepdim=True) / math.sqrt(C),
                    shift=shift, ring_mix=ring / self.ring_size.sqrt(), ring=ring_trace / (C * self.ring_size).sqrt(),
                    band_mix=band / self.band_size.sqrt(), band=band_trace / (C * self.band_size).sqrt(),
                    elem=elem, spatial=elem.sum(1) / math.sqrt(C))

    def operator(self, name: str, g: torch.Tensor):
        """s -> (sum_m g_m P_m) s for family coordinates g (base-shaped, zero outside the family's mask), batched over s."""
        g = g.double()
        if not self.image:
            if name == "scalar":
                return lambda s: (g.reshape(()) / math.sqrt(self.d)) * s
            if name == "elementwise":
                return lambda s: g.to(s.dtype) * s
            M = g.reshape(self.d, self.d).to(torch.float32)
            return lambda s: (s.flatten(1) @ M.to(s.dtype).T).reshape(s.shape)
        C, H = self.C, self.H
        base = self.masks[name][0]
        if base == "scalar":
            return lambda s: (g.reshape(()) / math.sqrt(self.d)).to(s.dtype) * s
        if base == "elem":
            return lambda s: g.to(s.dtype) * s
        if base == "spatial":
            return lambda s: (g / math.sqrt(C)).to(s.dtype) * s
        if base == "shift":  # out_c(p) = sum_{c', delta} g[c, c', delta] s_c'(p + delta) / sqrt(HW): spectrum conj(K^) S^
            K = torch.fft.fft2(g).conj() / H  # [C, C, H, H]
        elif base in ("ring_mix", "band_mix"):
            idx, size = (self.ring, self.ring_size) if base == "ring_mix" else (self.band, self.band_size)
            K = (g / size.sqrt())[:, :, idx].to(torch.complex128)  # [C, C, H, H]
        else:  # ring / band, shared across channels
            idx, size = (self.ring, self.ring_size) if base == "ring" else (self.band, self.band_size)
            K = (torch.eye(C, dtype=torch.float64, device=g.device)[:, :, None, None] * (g / (C * size).sqrt())[idx]).to(torch.complex128)

        def apply(s: torch.Tensor) -> torch.Tensor:
            Sf = torch.fft.fft2(s.double())
            return torch.fft.ifft2(torch.einsum("cdyx,bdyx->bcyx", K, Sf)).real.to(s.dtype)
        return apply

    def full(self, name: str, mean: torch.Tensor) -> torch.Tensor:
        """Base-shaped coordinates with the family's mask applied (zero elsewhere)."""
        mask = self.masks[name][1]
        return mean if mask is None else mean * mask


# ---- statistics -----------------------------------------------------------------------------------------------------------

def stats(P: torch.Tensor, D: torch.Tensor, counts: torch.Tensor) -> dict:
    """Module-doc statistics from the fold pair sums P[f, g] = sum_{i in f, l in g} a_i . a_l, D[f] = sum_{i in f} |a_i|^2."""
    P, D, c = P.double().cpu(), D.double().cpu(), counts.double().cpu()
    n, K = float(c.sum()), len(c)
    U_f = (P.diagonal() - D) / (c * (c - 1))
    M = P / (c[:, None] * c[None])  # m_f . m_g
    off = ~torch.eye(K, dtype=torch.bool)
    norms = M.diagonal().clamp_min(1e-300).sqrt()
    cos = (M / (norms[:, None] * norms[None]))[off.triu()] if K > 1 else torch.zeros(1)
    U = (P.sum() - D.sum()) / (n * (n - 1))
    # delete-one-fold jackknife of U on all n: remove fold f's rows and columns of P and its D
    nf = n - c
    Uf = (P.sum() - 2 * P.sum(1) + P.diagonal() - (D.sum() - D)) / (nf * (nf - 1))
    se = float(((K - 1) / K * (Uf - Uf.mean()).square().sum()).sqrt()) if K > 1 else None
    return dict(U=float(U), U_se=se, z=float(U) / se if se else None, naive=float(P.sum() / n ** 2), m2=float(D.sum() / n),
                fold_U_mean=float(U_f.mean()), fold_U_se=float(U_f.std() / math.sqrt(K)) if K > 1 else None,
                cross=float(M[off].mean()) if K > 1 else None, fold_cos=float(cos.mean()))


class Accumulator:
    """Per-fold sums of the per-sample coordinates (and their squares) of one base array, for one objective and pair."""

    def __init__(self, shape, folds: int, device):
        self.sum = torch.zeros(folds, *shape, dtype=torch.float64, device=device)
        self.sq = torch.zeros(folds, *shape, dtype=torch.float64, device=device)

    def add(self, a: torch.Tensor, fold: torch.Tensor) -> None:
        self.sum.index_add_(0, fold, a)
        self.sq.index_add_(0, fold, a * a)

    def pair_sums(self, mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        s, q = (self.sum, self.sq) if mask is None else (self.sum * mask, self.sq * mask)
        s = s.flatten(1)
        return s @ s.T, q.flatten(1).sum(1)


# ---- state-change metric --------------------------------------------------------------------------------------------------

def inv_sqrt(K: torch.Tensor, rel: float = 1e-9) -> torch.Tensor:
    """Pseudo-inverse square root of symmetric / Hermitian PSD matrices [..., m, m] (eigenvalues below rel * max dropped)."""
    e, V = torch.linalg.eigh(K)
    keep = e > rel * e.amax(-1, keepdim=True).clamp_min(1e-300)
    w = torch.where(keep, e.clamp_min(1e-300).rsqrt(), torch.zeros_like(e))
    return (V * w.unsqueeze(-2).to(V.dtype)) @ V.mH


class StateMetric:
    """Second-order statistics of every source s_j over the n samples, and each family's coordinates whitened in the
    state-change metric: b = sqrt(d) M^{-1/2} a, M_mn = E[<P_m s, P_n s>], so |mean b|^2 = d g^T M^{-1} g is the squared steepest
    rate of J per unit RMS (over elements) change of the perturbed state x_{k+1}, and the U-statistics of b are unbiased for it
    (M estimated on the same n samples). Dense is left out for image samples (M = I (x) E[s s^T] is rank-deficient at n < d)."""

    def __init__(self, fam: Families, nsrc: int, device):
        self.fam, self.count = fam, 0
        self.sq = torch.zeros(nsrc, *fam.shape, dtype=torch.float64, device=device)
        if fam.image:
            C, H = fam.C, fam.H
            self.spec = torch.zeros(nsrc, C, C, H, H, dtype=torch.complex128, device=device)  # sum conj(S_c') S_d'
        else:
            self.outer = torch.zeros(nsrc, fam.d, fam.d, dtype=torch.float64, device=device)

    @property
    def names(self) -> list[str]:
        return [f for f in self.fam.masks] if self.fam.image else list(self.fam.masks)

    def add(self, srcs: list[torch.Tensor]) -> None:
        for j, s in enumerate(srcs):
            s = s.double()
            self.sq[j] += (s * s).sum(0)
            if self.fam.image:
                S = torch.fft.fft2(s)
                self.spec[j] += (S.conj()[:, :, None] * S[:, None]).sum(0)
            else:
                f = s.flatten(1)
                self.outer[j] += f.T @ f
        self.count += len(srcs[0])

    def finalize(self) -> None:
        """Whitening operators per source and family."""
        fam, n, d = self.fam, self.count, self.fam.d
        rd = math.sqrt(d)
        self.W = []
        for j in range(len(self.sq)):
            Esq = self.sq[j] / n
            w = dict(scalar=torch.full((1,), rd / math.sqrt(float(Esq.sum()) / d), dtype=torch.float64, device=Esq.device),
                     elementwise=rd * Esq.clamp_min(1e-300).rsqrt() * (Esq > 0))
            if not fam.image:
                w["dense"] = rd * inv_sqrt(self.outer[j] / n)
                self.W.append(w)
                continue
            C, H = fam.C, fam.H
            HW = H * H
            spec = self.spec[j] / n
            R = torch.fft.ifft2(spec).real  # E sum_p s_c'(p) s_d'(p + Delta)
            Esp = Esq.sum(0) / C
            w["spatial"] = rd * Esp.clamp_min(1e-300).rsqrt() * (Esp > 0)
            for name in ["channel_diag", "channel_mix"] + [f"{p}conv{k}" for k in CONV_SIZES for p in ("depthwise_", "")]:
                r = 0 if name.startswith("channel") else int(name[-1]) // 2
                off = torch.arange(-r, r + 1, device=R.device)
                dy, dx = (v.flatten() for v in torch.meshgrid(off, off, indexing="ij"))
                if name == "channel_diag" or name.startswith("depthwise"):
                    K = torch.stack([R[c, c][(dy[None] - dy[:, None]) % H, (dx[None] - dx[:, None]) % H] for c in range(C)]) / HW
                    w[name] = (rd * inv_sqrt(K), dy % H, dx % H)  # per output channel c, over delta
                else:
                    cp = torch.arange(C, device=R.device).repeat_interleave(len(dy))
                    ddy, ddx = dy.repeat(C), dx.repeat(C)
                    K = R[cp[:, None], cp[None], (ddy[None] - ddy[:, None]) % H, (ddx[None] - ddx[:, None]) % H] / HW
                    w[name] = (rd * inv_sqrt(K), cp, ddy % H, ddx % H)  # shared by every output channel, over (c', delta)
            A = spec.conj().permute(2, 3, 0, 1)  # [H, H, C, C] = E[S(f) S(f)^H]
            w["circulant"] = rd * inv_sqrt(A)
            Sd = spec.diagonal(dim1=0, dim2=1).real.permute(2, 0, 1)  # [C, H, H] E|S_c(f)|^2
            w["circulant_depthwise"] = rd * Sd.clamp_min(1e-300).rsqrt() * (Sd > 1e-9 * Sd.amax())
            for kind, idx, size, count in (("ring", fam.ring, fam.ring_size, fam.R), ("band", fam.band, fam.band_size, fam.Bn)):
                P = torch.zeros(C, C, count, dtype=torch.complex128, device=R.device).index_add_(2, idx.flatten(), spec.reshape(C, C, -1)).real
                P = P / (HW * size)  # <P_r s_c', P_r s_d'> / |r|
                w[f"{kind}_mix"] = rd * inv_sqrt(P.permute(2, 0, 1))  # [count, C, C]
                Pd = P.diagonal(dim1=0, dim2=1)  # [count, C]
                w[f"{kind}_channel"] = rd * Pd.clamp_min(1e-300).rsqrt() * (Pd > 0)
                Ps = Pd.sum(1) / C
                w[kind] = rd * Ps.clamp_min(1e-300).rsqrt() * (Ps > 0)
            self.W.append(w)

    def whiten(self, coords: dict[str, torch.Tensor], j: int) -> dict[str, torch.Tensor]:
        """Whitened coordinates [b, D] (real) of every family for source j, from Families.coordinates output."""
        w, b = self.W[j], len(coords["scalar"])
        out = dict(scalar=coords["scalar"] * w["scalar"], elementwise=(coords["elem"] * w["elementwise"]).flatten(1))
        if not self.fam.image:
            if "dense" in w:
                out["dense"] = (coords["outer"] @ w["dense"].T).flatten(1)
            return out
        C = self.fam.C
        sh = coords["shift"]
        out["spatial"] = (coords["spatial"] * w["spatial"]).flatten(1)
        for name, v in w.items():
            if not isinstance(v, tuple):
                continue
            if len(v) == 3:  # channel-diagonal: per output channel c
                M, iy, ix = v
                a = torch.stack([sh[:, c, c][:, iy, ix] for c in range(C)], 1)  # [b, C, L]
                out[name] = torch.einsum("cml,bcl->bcm", M, a).flatten(1)
            else:
                M, cp, iy, ix = v
                a = sh[:, :, cp, iy, ix]  # [b, C, L]
                out[name] = (a @ M.T).flatten(1)
        F = torch.fft.fft2(sh)  # [b, C, C', H, H]
        z = torch.einsum("yxde,bceyx->bcdyx", w["circulant"], F)
        out["circulant"] = torch.cat([z.real, z.imag], 1).flatten(1)
        zd = F.diagonal(dim1=1, dim2=2).permute(0, 3, 1, 2) * w["circulant_depthwise"]  # [b, C, H, H]
        out["circulant_depthwise"] = torch.cat([zd.real, zd.imag], 1).flatten(1)
        for kind in ("ring", "band"):
            a = coords[f"{kind}_mix"]  # [b, C, C', count]
            out[f"{kind}_mix"] = torch.einsum("rde,bcer->bcdr", w[f"{kind}_mix"], a).flatten(1)
            out[f"{kind}_channel"] = (a.diagonal(dim1=1, dim2=2) * w[f"{kind}_channel"]).flatten(1)
            out[kind] = coords[kind] * w[kind]
        return out


# ---- rollouts -------------------------------------------------------------------------------------------------------------

def rollout_taps(backbone, alpha: torch.Tensor, W: torch.Tensor, t: torch.Tensor, z: torch.Tensor, y):
    """analysis.rollout_copies (per-sample coefficient copies, same arithmetic) with a zero tap added to every x_{k+1}.
    Returns (sample, x_0, [v_0 .. v_{N-1}], [tap_1 .. tap_N])."""
    shape = (-1,) + (1,) * (z.dim() - 1)
    c = lambda v: v.to(z.dtype).view(shape)  # noqa: E731
    den = lambda u, sigma: backbone.denoise(u, sigma, y)  # noqa: E731
    x0 = c(1 - t[:, 0]) * z
    x, vs, taps = x0, [], []
    for k in range(W.shape[1]):
        u, sigma = x / c(t[:, k]), c(level(t[:, k]))
        d = checkpoint(den, u, sigma, use_reentrant=False)
        vs.append((d - x) / c(1 - t[:, k]))
        x = c(alpha[:, k]) * x0
        for j, v in enumerate(vs):
            x = x + c(W[:, k, j]) * v
        tap = torch.zeros_like(x, requires_grad=True)
        taps.append(tap)
        x = x + tap
    return backbone.sample_from(x / c(t[:, -1]), c(level(t[:, -1]))), x0, vs, taps


@torch.no_grad()
def rollout_relaxed(backbone, vf: VelocityForm, z: torch.Tensor, y, correction=None, capture: bool = False):
    """velocity_form.generate (grid_coupling) with x_{k+1} += correction(k, [x_0, v_0 .. v_k]) when given.
    capture: return (sample, [x_0, v_0 .. v_{N-1}])."""
    vf = vf.to(device=z.device)
    den = lambda u, sigma: backbone.denoise(u, sigma, y)  # noqa: E731
    x0 = (1 - vf.t[0]) * z
    x, vs = x0, []
    for k in range(vf.n):
        u = x / vf.t[k]
        vs.append((den(u, level(vf.t[k]).to(z.dtype)) - x) / (1 - vf.t[k]))
        x = vf.alpha[k] * x0
        for j, v in enumerate(vs):
            x = x + vf.W[k, j] * v
        if correction is not None:
            x = x + correction(k, [x0] + vs)
    t_end = vf.t[-1]
    x = backbone.sample_from(x / t_end, level(t_end).to(z.dtype))
    return (x, [x0] + vs) if capture else x


def pair_names(n: int) -> list[tuple[int, int, str]]:
    """(k, source index, label) for x_{k+1} <- source; source 0 is x_0, source j + 1 is v_j."""
    return [(k, j, f"x{k + 1}<-{'x0' if j == 0 else f'v{j - 1}'}") for k in range(n) for j in range(k + 2)]


# ---- diagnosis ------------------------------------------------------------------------------------------------------------

def diagnose(backbone, saved: dict, n: int = 1000, folds: int = FOLDS, chunk: int | None = None, split: str = "test",
             keep: bool = False) -> tuple[dict, dict | None]:
    """Certificates of every family for both objectives on split[:n] (module doc). keep: also return what validate() needs."""
    clock = time.time()
    endpoint.strict(backbone)
    dev, chunk = backbone.device, chunk or backbone.train_batch
    point = analysis.as_point(saved, dev)
    vf = analysis.detached(point.velocity())
    assert vf.tau is None, "the relaxation is defined on grid-coupled controls"
    N = vf.n
    data = backbone.split(split)
    assert n <= len(data["noise"]), f"{split} has {len(data['noise'])} noises"
    noise, ref = data["noise"][:n], data["ref"][:n]
    label = None if data["label"] is None else data["label"][:n]
    cost, bank = backbone.cost(), torch.load(backbone.data / "bank.pt").to(dev).double()
    fam = Families(noise.shape[1:], dev)
    metric = StateMetric(fam, N + 1, dev)
    parts = []
    for i in range(0, n, backbone.sample_batch):  # analysis.samples, also collecting the source statistics
        xb, srcs = rollout_relaxed(backbone, vf, noise[i:i + backbone.sample_batch], None if label is None else label[i:i + backbone.sample_batch], capture=True)
        metric.add(srcs)
        parts.append(xb)
    metric.finalize()
    x = torch.cat(parts)
    del parts, srcs
    J_mmd, lam_feat = analysis.mmd_value(cost, backbone, x, bank, grad=True)
    out = dict(space=point.name, nfe=N, n=n, split=f"{split}[:{n}]", folds=folds, heldout=dict(mmd=J_mmd, mse=analysis.mse_value(x, ref)))
    del x
    pairs = pair_names(N)
    fold_of = (torch.arange(n, device=dev) * folds) // n
    counts = torch.bincount(fold_of, minlength=folds)
    acc = {o: [{b: Accumulator(shp, folds, dev) for b, shp in fam.bases.items()} for _ in pairs] for o in OBJECTIVES}
    acc_state = {o: [{} for _ in pairs] for o in OBJECTIVES}  # family -> Accumulator of whitened coordinates (created on first use)
    gram = not fam.outer
    store = {o: [[] for _ in range(N)] for o in OBJECTIVES}  # lam_{k+1} per objective (dense Gram / validation)
    sources = [[] for _ in range(N + 1)]
    coef = {o: [] for o in OBJECTIVES}
    for i in range(0, n, chunk):
        z, yb = noise[i:i + chunk], None if label is None else label[i:i + chunk]
        A, Wc, T = analysis.copies(vf.to(device=dev), len(z))
        xs, x0, vs, taps = rollout_taps(backbone, A, Wc, T, z, yb)
        src = [x0.detach()] + [v.detach() for v in vs]
        if gram or keep:
            for j, s in enumerate(src):
                sources[j].append(s.float())
        fb = fold_of[i:i + chunk]
        for o in OBJECTIVES:
            if o == "mse":
                tot = (xs.double() - ref[i:i + chunk].double()).flatten(1).square().mean(1).sum()
            else:
                tot = (cost.features(backbone, xs, grad=True).double() * lam_feat[i:i + chunk]).sum() * n
            grads = torch.autograd.grad(tot, taps + [A, Wc, T], retain_graph=o != OBJECTIVES[-1], allow_unused=True)
            lams = [g.detach() for g in grads[:N]]
            coef[o].append(torch.cat([(torch.zeros_like(v) if g is None else g).reshape(len(z), -1) for g, v in zip(grads[N:], (A, Wc, T))], 1).detach().double())
            for p, (k, j, _) in enumerate(pairs):
                co = fam.coordinates(lams[k], src[j])
                for b, a in co.items():
                    acc[o][p][b].add(a, fb)
                for name, bw in metric.whiten(co, j).items():
                    if name not in acc_state[o][p]:
                        acc_state[o][p][name] = Accumulator(bw.shape[1:], folds, dev)
                    acc_state[o][p][name].add(bw, fb)
            if gram or keep:
                for k in range(N):
                    store[o][k].append(lams[k].float())
        del xs, x0, vs, taps, src
    out["seconds_backward"] = round(time.time() - clock)
    sources = [torch.cat(s) for s in sources] if sources[0] else None
    store = {o: [torch.cat(v) for v in store[o]] for o in OBJECTIVES} if (gram or keep) else None

    # scalar coordinates vs the per-sample coefficient gradients (dJ/dW[k, j] = <lam_{k+1}, v_j>, dJ/dalpha_k = <lam_{k+1}, x_0>)
    check = {}
    for o in OBJECTIVES:
        g = torch.cat(coef[o]).mean(0)
        want = torch.stack([g[k] if j == 0 else g[N + k * N + j - 1] for k, j, _ in pairs])
        got = torch.stack([acc[o][p]["scalar"].sum.sum() / n * math.sqrt(fam.d) for p in range(len(pairs))])
        check[o] = float((got - want).abs().max() / want.abs().max())
    out["check_scalar_vs_coefficient_gradient_maxrel"] = check

    # in-space residual: own free coordinates through the Jacobian of the point
    coords, Jac = analysis.coordinates(point), analysis.jacobian(point)
    own = {}
    for o in OBJECTIVES:
        g = torch.cat(coef[o]) @ Jac.to(dev)
        own[o] = dict(all=stats(*fold_sums(g, fold_of, folds), counts),
                      groups={k: stats(*fold_sums(g[:, [i for i, c in enumerate(coords) if c[0] == k]], fold_of, folds), counts) for k in point.params})
    out["own_space"] = dict(coordinates=[c[2] for c in coords], **own)

    # certificates
    cert, small = {}, {}
    for o in OBJECTIVES:
        cert[o], small[o] = {}, {}
        for name in fam.names:
            per = []
            for p, (k, j, _) in enumerate(pairs):
                if name == "dense" and gram:
                    per.append(gram_sums(store[o][k], sources[j], fold_of, folds))
                else:
                    base, mask = fam.masks[name]
                    per.append(acc[o][p][base].pair_sums(mask))
            row = dict(dim=fam.dim(name), per_pair=[stats(P, D, counts) for P, D in per])
            for part, sel in (("total", lambda j: True), ("total_x0", lambda j: j == 0), ("total_v", lambda j: j > 0)):
                Ps = [per[p] for p, (_, j, _) in enumerate(pairs) if sel(j)]
                P, D = sum(P for P, _ in Ps), sum(D for _, D in Ps)
                row[part] = dict(stats(P, D, counts), fold_pair_sums=P.cpu().tolist(), fold_diag_sums=D.cpu().tolist())
            cert[o][name] = row
        for name in SMALL:
            if name not in fam.masks:
                continue
            base, mask = fam.masks[name]
            entry = []
            for p in range(len(pairs)):
                a = acc[o][p][base]
                s, q = a.sum.sum(0), a.sq.sum(0)
                U = (s * s - q) / (n * (n - 1))
                m = s / n
                if mask is not None:
                    U, m = U[mask], m[mask]
                entry.append(dict(mean=m.flatten().tolist(), U=U.flatten().tolist()))
            small[o][name] = entry
    cert_state, ring_state = {}, {}
    for o in OBJECTIVES:
        cert_state[o] = {}
        for name in metric.names:
            per = [acc_state[o][p][name].pair_sums(None) for p in range(len(pairs))]
            row = dict(per_pair=[stats(P, D, counts) for P, D in per])
            for part, sel in (("total", lambda j: True), ("total_x0", lambda j: j == 0), ("total_v", lambda j: j > 0)):
                Ps = [per[p] for p, (_, j, _) in enumerate(pairs) if sel(j)]
                P, D = sum(P for P, _ in Ps), sum(D for _, D in Ps)
                row[part] = dict(stats(P, D, counts), fold_pair_sums=P.cpu().tolist(), fold_diag_sums=D.cpu().tolist())
            cert_state[o][name] = row
        if fam.image:  # per-ring U of ring_mix in the state metric (rings are separate blocks of its metric)
            prof = []
            for p in range(len(pairs)):
                a = acc_state[o][p]["ring_mix"]
                s_, q = a.sum.sum(0), a.sq.sum(0)
                prof.append(((s_ * s_ - q) / (n * (n - 1))).reshape(fam.C, fam.C, fam.R).sum((0, 1)).tolist())
            ring_state[o] = prof
    out.update(pairs=[lab for *_, lab in pairs], families={nm: fam.dim(nm) for nm in fam.names}, certificates=cert, coordinates_small=small,
               certificates_state=cert_state, ring_profile_state=ring_state)
    if fam.image:
        out["frequency"] = dict(ring_size=fam.ring_size.tolist(), band_edges=fam.band_edges, band_size=fam.band_size.tolist())
    out["seconds"] = round(time.time() - clock)
    kept = None
    if keep:
        means = {o: [{b: a.sum.sum(0) / n for b, a in acc[o][p].items()} for p in range(len(pairs))] for o in OBJECTIVES}
        kept = dict(vf=vf, fam=fam, pairs=pairs, means=means, lams=store, sources=sources, cert=cert, J=out["heldout"])
    return out, kept


def fold_sums(a: torch.Tensor, fold: torch.Tensor, folds: int) -> tuple[torch.Tensor, torch.Tensor]:
    s = torch.zeros(folds, a.shape[1], dtype=torch.float64, device=a.device).index_add_(0, fold, a.double())
    q = torch.zeros(folds, dtype=torch.float64, device=a.device).index_add_(0, fold, a.double().square().sum(1))
    return s @ s.T, q


def gram_sums(lam: torch.Tensor, s: torch.Tensor, fold: torch.Tensor, folds: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense family: P[f, g] = sum_{i in f, l in g} (lam_i . lam_l)(s_i . s_l), D[f] = sum_{i in f} |lam_i|^2 |s_i|^2."""
    L, S = lam.flatten(1).double(), s.flatten(1).double()
    H = (L @ L.T) * (S @ S.T)
    onehot = torch.nn.functional.one_hot(fold, folds).double()
    return onehot.T @ H @ onehot, onehot.T @ H.diagonal()


# ---- validation -----------------------------------------------------------------------------------------------------------

def direction(kept: dict, objective: str, name: str):
    """(correction(k, sources) of the unit descent direction -mean a / ||mean a|| over all pairs, ||mean a||, unbiased slope)."""
    fam, pairs, means = kept["fam"], kept["pairs"], kept["means"][objective]
    ops, sq = {}, 0.0
    for p, (k, j, _) in enumerate(pairs):
        if name == "dense" and not fam.outer:
            L, S = kept["lams"][objective][k], kept["sources"][j]
            n = len(L)
            op = (lambda L, S, n: lambda s: (L.T @ (S.flatten(1) @ s.flatten(1).T.to(S.dtype)) / n).T.reshape(s.shape).to(s.dtype))(L.flatten(1), S, n)
            sq += float(gram_sums(L, S, torch.zeros(n, dtype=torch.long, device=L.device), 1)[0].sum()) / n ** 2
        else:
            base, _ = fam.masks[name]
            g = fam.full(name, means[p][base])
            sq += float(g.square().sum())
            op = fam.operator(name, g)
        ops.setdefault(k, []).append((j, op))
    norm = math.sqrt(sq)
    U = kept["cert"][objective][name]["total"]["U"]

    def correction(k, srcs, eps):
        out = 0
        for j, op in ops.get(k, []):
            out = out + op(srcs[j])
        return -eps / norm * out
    return correction, norm, U / norm


@torch.no_grad()
def validate(backbone, kept: dict, split: str, n: int, families: list[str], fractions=(-0.05, 0.02, 0.05, 0.1, 0.2)) -> dict:
    """Held-out J_mse and J_mmd along each family's descent direction of each objective (module doc). eps for fraction q is
    q * J / slope (slope = the unbiased predicted rate U / ||mean a||, or the in-sample ||mean a|| when U <= 0), so first-order
    theory predicts a relative decrease q of the direction's own objective; q < 0 is an ascent check."""
    clock = time.time()
    data = backbone.split(split)
    noise, ref = data["noise"][:n], data["ref"][:n]
    label = None if data["label"] is None else data["label"][:n]
    cost, bank = backbone.cost(), torch.load(backbone.data / "bank.pt").to(backbone.device).double()
    vf, batch = kept["vf"], backbone.sample_batch

    def J(correction=None) -> tuple[dict, torch.Tensor]:
        x = torch.cat([rollout_relaxed(backbone, vf, noise[i:i + batch], None if label is None else label[i:i + batch], correction)
                       for i in range(0, n, batch)])
        return dict(mse=analysis.mse_value(x, ref), mmd=analysis.mmd_value(cost, backbone, x, bank)), x
    base, x0 = J()
    out = dict(split=f"{split}[:{n}]", base=base, runs=[])
    for o in OBJECTIVES:
        for name in families:
            corr, norm, slope_u = direction(kept, o, name)
            slope = slope_u if slope_u > 0 else norm
            for q in fractions:
                eps = q * base[o] / slope
                got, x = J(lambda k, srcs: corr(k, srcs, eps))
                rms = float((x.double() - x0.double()).square().mean().sqrt())
                out["runs"].append(dict(objective=o, family=name, fraction=q, eps=eps, mean_norm=norm, slope_unbiased=slope_u,
                                        predicted_rel=dict(unbiased=-eps * slope_u / base[o], in_sample=-eps * norm / base[o]),
                                        J=got, rel_change={k: got[k] / base[k] - 1 for k in OBJECTIVES}, rms_sample_change=rms))
    out["seconds"] = round(time.time() - clock)
    return out
