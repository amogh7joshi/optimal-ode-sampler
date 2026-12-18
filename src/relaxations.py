"""Single relaxations of the paper tableau (S2, free endpoint): the conventions it keeps, each freed alone (Directive B).

Denoiser form (tableau.py): stage k calls the network at level s_k on the state u_k = c_k z + sum_{j<k} B[k, j] D_j, and the
sample is sample_from(u_N, c_N). S2 ties everything to one level a_k per stage (a_0 fixed, log a_1..a_N free, B free below its
sub-diagonal):
    c_k = a_k (noise coefficient),  s_k = a_k (evaluation level),  sum_j B[k, j] = 1 - a_k / a_0 (rows k = 1..N).
Per stage the general linear family has three numbers (c_k, s_k, row sum); S2 keeps one. The conventions and the coordinates
that freeing each one adds (all zero at the S2 point, so a relaxed point starts with the S2 samples exactly):
- levels (s = a)        : ds_k = log(s_k / a_k), k = 0..N-1 (s_0: the first evaluation level).
- consistency (rows)    : dr_k = row sum - (1 - a_k / a_0), k = 1..N (the sub-diagonal B[k, k-1] carries it).
- x0_scale              : dc_k = log(c_k / a_k), k = 1..N-1: the noise coefficient of an evaluated state moves while its level
                          and its row sum stay tied to a_k (velocity form: alpha_k free with t, tau and the W row sums kept).
                          c_N is the endpoint itself (free in S2), so the last row is not repeated here.
- endpoint              : log a_N (S2 with fixed endpoint holds it; free in the paper solver).
- history               : B[k, j] for j <= k - 4 (outputs older than the 3 most recent; S1 zeroes them, S2 frees them).
- afs                   : lam, D_0 = lam D_net(u_0, s_0) + (1 - lam) afs_denoise(u_0, s_0) (tableau.py); lam = 1 is the network.
                          Training the AFS relaxation itself uses the tableau path (train.py --afs: one analytical stage more).
Levels and x0_scale both make the noise coefficient differ from the level the network is told; they differ in which of the
two the row sum follows. Any two of {levels, consistency, x0_scale} together give the full per-stage family.
"""
import numpy as np
import torch

import tableau

CONVENTIONS = ("endpoint", "levels", "consistency", "x0_scale", "history", "afs")
TRAINABLE = ("levels", "consistency", "x0_scale")  # trained here; afs: tableau path; endpoint: S2 free vs fixed


class RelaxedTableau:
    """S2 tableau plus the coordinates of the conventions in `free` (module doc). params: name -> leaf tensor."""

    def __init__(self, a, B, free=(), dtype=torch.float32, device="cuda", afs_blend: bool = False, afs: bool = False):
        """afs_blend (prices): every coordinate present, incl. lam. afs: stage 0 is the analytical first step (no network call)."""
        a, B = np.asarray(a, np.float64), np.asarray(B, np.float64)
        n = B.shape[1]
        assert set(free) <= set(TRAINABLE), free
        assert not (afs and afs_blend)
        self.n, self.a0, self.free, self.dtype, self.afs = n, float(a[0]), tuple(free), dtype, afs
        t = lambda v: torch.tensor(np.asarray(v, np.float64), dtype=dtype, device=device)  # noqa: E731
        self.below = t(np.tril(np.ones((n + 1, n)), -2))
        self.sub = t(np.tril(np.ones((n + 1, n)), -1)) - self.below
        self.params = dict(log_a=t(np.log(a[1:])), free_B=t(B) * self.below)
        resid = B.sum(1)[1:] - (1 - a[1:] / a[0])
        assert np.abs(resid).max() < 1e-4, f"not an S2 point: row-sum residual {np.abs(resid).max():.2e}"
        zeros = dict(levels=("ds", n), consistency=("dr", n), x0_scale=("dc", n - 1))
        for name, (key, size) in zeros.items():
            if name in free or afs_blend:  # afs_blend (prices): every coordinate present
                self.params[key] = t(np.zeros(size))
        if afs_blend:
            self.params["lam"] = t([1.0])
        for p in self.params.values():
            p.requires_grad_()

    @classmethod
    def euler(cls, backbone, n: int, free=(), dtype=torch.float32, afs: bool = False):
        """The S2 Euler / DDIM start on backbone.grid(n) (as control_spaces.S2FullHistory.euler), relaxation coordinates 0;
        afs: n network calls on n + 1 stages, the first analytical (as shooting.learn)."""
        return cls(*tableau.ddim(backbone.grid(n + afs)), free, dtype, backbone.device, afs=afs)

    def build(self):
        """(c [N+1], B [N+1, N], s [N], lam or None) in self.dtype, differentiable."""
        p, n = self.params, self.n
        a = torch.cat([p["log_a"].new_full((1,), self.a0), p["log_a"].exp()])
        c = a.clone()
        if "dc" in p:
            c = torch.cat([a[:1], a[1:n] * p["dc"].exp(), a[n:]])
        s = a[:n] * p["ds"].exp() if "ds" in p else a[:n]
        target = 1 - a / self.a0
        if "dr" in p:
            target = torch.cat([target[:1], target[1:] + p["dr"]])
        Bb = p["free_B"] * self.below
        B = Bb + self.sub * (target - Bb.sum(1))[:, None]
        return c, B, s, p.get("lam")

    def groups(self, lr_grid: float, lr_weights: float) -> list[dict]:
        """Adam groups: levels (log a, ds, dc) at lr_grid, weights (B, dr) at lr_weights (shooting.LR_GRID, LR_WEIGHTS)."""
        grid = [self.params[k] for k in ("log_a", "ds", "dc") if k in self.params]
        rest = [self.params[k] for k in ("free_B", "dr") if k in self.params]
        return [dict(params=grid, lr=lr_grid), dict(params=rest, lr=lr_weights)]

    def generate(self, backbone, z, y, grad: bool = False):
        c, B, s, lam = self.build()
        u = rollout(lambda v, l: backbone.denoise(v, l, y), z, c, B, s, lam, grad, self.afs)
        return backbone.sample_from(u, c[-1])

    def progress(self) -> str:
        c, B, s, _ = self.build()
        extra = "".join(f" {k} {self.params[k].detach().abs().max().item():.2g}" for k in ("ds", "dr", "dc") if k in self.params)
        return f"a_N {c[-1].item():.3g}{extra}"

    def saved(self) -> dict:
        """(a, B, s) for tableau.save: a = the noise coefficients c (tableau.rollout / evaluate.py read them so)."""
        c, B, s, _ = (v.detach().double() if v is not None else None for v in self.build())
        return dict(a=c, B=B, s=s)


def rollout(denoise, z, c, B, s, lam=None, grad: bool = False, afs: bool = False):
    """tableau.rollout with an optional AFS blend of stage 0 (lam = 1: the network alone); afs: stage 0 analytical only."""
    outs = []
    for k in range(B.shape[1] + 1):
        u = c[k].to(z.dtype) * z
        for j, d in enumerate(outs):
            u = u + B[k, j].to(z.dtype) * d
        if k == B.shape[1]:
            return u
        level = s[k].to(z.dtype)
        if k == 0 and afs:
            outs.append(tableau.afs_denoise(u, level))
            continue
        d = torch.utils.checkpoint.checkpoint(denoise, u, level, use_reentrant=False) if grad else denoise(u, level)
        if k == 0 and lam is not None:
            lt = lam.to(z.dtype)
            d = lt * d + (1 - lt) * tableau.afs_denoise(u, level)
        outs.append(d)


def coordinates(point: RelaxedTableau) -> dict[str, list[tuple[str, int, str]]]:
    """Per convention: (parameter, flat index, label) of its freed coordinates in point.params."""
    n = point.n
    out = dict(endpoint=[("log_a", n - 1, "log a_N")],
               levels=[("ds", k, f"log s_{k}/a_{k}") for k in range(n)],
               consistency=[("dr", k - 1, f"row {k}") for k in range(1, n + 1)],
               x0_scale=[("dc", k - 1, f"log c_{k}/a_{k}") for k in range(1, n)],
               history=[("free_B", k * n + j, f"B[{k},{j}]") for k in range(n + 1) for j in range(n) if j <= k - 4],
               afs=[("lam", 0, "lam")])
    return {k: [c for c in v if c[0] in point.params] for k, v in out.items()}
