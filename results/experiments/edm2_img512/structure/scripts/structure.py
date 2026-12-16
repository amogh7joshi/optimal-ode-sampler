"""Structure study on EDM2-S guid-fid: ours full-history (A1) vs GS (A2, official code path) vs GS's class in non-redundant tableau coordinates (A3) vs constrained tableaux (A4).
Tableau (unit noise z, EDM network inputs): u_k = a_k z + sum_{j<k} B_kj F_j, F_k = D(u_k; tau_k), y = a_N z + sum_j B_Nj F_j; a_0 = 80 in every arm (GS with input feed alpha(t'_0) 80 z).
Constraints, eliminated exactly: c1 row sums sum_j B_kj = 1 - a_k/80 (k >= 1; B_{k,k-1} eliminated), c2 a_N = 0.002, c3 tau_k = a_k.
CLI: check | design | shard | report | submit."""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
ST = Path(__file__).resolve().parents[1]
X = ST.parent
sys.path.insert(0, str(X / 'scripts'))
sys.path.insert(0, str(X.parent / 'formulations' / 'scripts'))
import oc_edm2 as oc  # noqa: E402
import edm2_common as ec  # noqa: E402
import design_edm2 as de  # noqa: E402
import check_edm2 as ce  # noqa: E402

# check_edm2 disables TF32 at import; designs/evals keep the torch defaults used by every other arm
torch.backends.cudnn.allow_tf32 = True
DEV = 'cuda'
SMAX, SMIN = oc.SIGMA_MAX, oc.SIGMA_MIN
CONS = dict(A3=(), A4all=(1, 2, 3), A4sm=(1, 2, 3), A4no1=(2, 3), A4no2=(1, 3), A4no3=(1, 2))
E6 = dict(E6a=dict(bmode=1), E6b=dict(bmode=3), E6c=dict(freeze_grid=True))
ARMS = ['A2', 'A2o'] + [k for k in CONS if k != 'A4sm']
SEEDS = (123, 124, 125)
CTL = ST / 'controls'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I'
SCRIPT = 'edm2_img512/structure/scripts/structure.py'


def ddim_tableau(n):
    """DDIM/Euler on the EDM rho-7 grid as a tableau (float64)."""
    s = oc.rho_sigmas(n)
    B = np.zeros((n + 1, n))
    for k in range(n):
        r = s[k + 1] / s[k]
        B[k + 1] = r * B[k]
        B[k + 1, k] = 1 - r
    return s.copy(), B, s[:n].copy()


def fixed_b(a, order):
    """B of the variable-step Adams-Bashforth tableau of the given order on grid a (order 1 = DDIM/Euler): y = x / sigma obeys dy/d(1/sigma) = D, D = Lagrange polynomial in sigma through the last min(order, k+1) denoisers, integrated exactly against sigma^-2."""
    s, n = a.double(), len(a) - 1
    z = torch.zeros(1, dtype=s.dtype, device=s.device)
    cum, rows = torch.zeros(n, dtype=s.dtype, device=s.device), [torch.zeros(n, dtype=s.dtype, device=s.device)]
    for k in range(n):
        m = min(order, k + 1)
        nodes = s[k - m + 1:k + 1]
        hi, lo = s[k], s[k + 1]
        mom = [1 / lo - 1 / hi, torch.log(hi / lo), hi - lo]
        ws = []
        for i in range(m):
            coef, den = [torch.ones_like(lo)], torch.ones_like(lo)
            for p in range(m):
                if p != i:
                    coef = [(coef[q - 1] if q > 0 else 0 * lo) - nodes[p] * (coef[q] if q < len(coef) else 0 * lo) for q in range(len(coef) + 1)]
                    den = den * (nodes[i] - nodes[p])
            ws.append(sum(c * mm for c, mm in zip(coef, mom)) / den)
        cum = cum + torch.cat([z.repeat(k - m + 1), torch.stack(ws), z.repeat(n - k - 1)])
        rows.append(s[k + 1] * cum)
    return torch.stack(rows).to(a.dtype)


def tab_rollout(net, gnet, w, noise, labels, a, B, tau, grad=False):
    F = []
    for k in range(len(tau)):
        u = a[k] * noise
        for j in range(k):
            u = u + B[k, j] * F[j]
        s = tau[k].float()
        F.append(torch.utils.checkpoint.checkpoint(oc.guided, net, gnet, w, u, s, labels, use_reentrant=False) if grad else oc.guided(net, gnet, w, u, s, labels))
    y = a[-1] * noise
    for j in range(len(tau)):
        y = y + B[-1, j] * F[j]
    return y


class Tableau:
    """Free coordinates: log a_1..a_N (a_N dropped under c2), log tau (dropped under c3), B strictly lower (B_{k,k-1} dropped under c1)."""

    def __init__(self, a, B, tau, cons, dtype=torch.float32, lr_h=0.05, lr_c=0.02, softmax_sched=False, free_start=False, a_n=None, bmode=None, freeze_grid=False):
        n = len(tau)
        self.smin = SMIN if a_n is None else a_n
        self.n, self.cons, self.clip, self.sm, self.bmode = n, tuple(cons), None, softmax_sched, bmode
        t = lambda v: torch.tensor(np.asarray(v), dtype=dtype, device=DEV)
        if softmax_sched:
            assert tuple(cons) == (1, 2, 3)
            h = -np.diff(np.log(a))
            self.la = t(np.log(h / h.sum())).requires_grad_(True)
        else:
            self.la = t(np.log(a[1:n] if 2 in cons else a[1:])).requires_grad_(not freeze_grid)
        self.lt = None if 3 in cons else t(np.log(tau)).requires_grad_(True)
        self.sub = torch.zeros(n + 1, n, dtype=dtype, device=DEV)
        for k in range(1, n + 1):
            self.sub[k, k - 1] = 1.0
        self.bmask = torch.tril(torch.ones(n + 1, n, dtype=dtype, device=DEV), -1) - (self.sub if 1 in cons else 0)
        self.Bf = (t(B) * self.bmask).requires_grad_(bmode is None)
        self.l0 = t(0.0).requires_grad_(True) if free_start else None
        assert not (free_start and softmax_sched)
        la_p, b_p = ([] if freeze_grid else [self.la]), ([] if bmode else [self.Bf])
        self.params = la_p + b_p + ([self.lt] if self.lt is not None else []) + ([self.l0] if free_start else [])
        self.groups = ([{'params': la_p + ([self.lt] if self.lt is not None else []) + ([self.l0] if free_start else []), 'lr': lr_h}] if la_p or self.lt is not None or free_start else []) + ([{'params': b_p, 'lr': lr_c}] if b_p else [])
        self.n_raw = self.n_free = int((0 if freeze_grid else self.la.numel()) + (self.lt.numel() if self.lt is not None else 0) + (0 if bmode else self.bmask.sum().item()) + (1 if free_start else 0))

    def build(self, dtype=torch.float32):
        if self.sm:
            a = oc.sigmas_from_w(self.la.to(dtype))
            B = self.Bf.to(dtype) * self.bmask.to(dtype)
            return a, B + self.sub.to(dtype) * ((1 - a / SMAX) - B.sum(1)).unsqueeze(1), a[:self.n]
        parts = [torch.full((1,), SMAX, dtype=dtype, device=DEV) if self.l0 is None else SMAX * self.l0.to(dtype).exp().view(1), self.la.to(dtype).exp()]
        if 2 in self.cons:
            parts.append(torch.as_tensor(self.smin, dtype=dtype, device=DEV).reshape(1))
        a = torch.cat(parts)
        tau = a[:self.n] if 3 in self.cons else self.lt.to(dtype).exp()
        B = self.Bf.to(dtype) * self.bmask.to(dtype)
        if self.bmode:
            return a, fixed_b(a, self.bmode), tau
        if 1 in self.cons:
            B = B + self.sub.to(dtype) * ((1 - a / a[0]) - B.sum(1)).unsqueeze(1)
        return a, B, tau

    def rollout(self, ctx, noise, labels, grad=False):
        a, B, tau = self.build()
        return tab_rollout(ctx['net'], ctx['gnet'], ctx['w'], noise, labels, a, B, tau, grad)

    def tableau(self):
        with torch.no_grad():
            return [v.cpu().numpy() for v in self.build(torch.float64)]


class Recorder:
    """Fake network on coefficient vectors: records its (input, sigma) and returns the k-th basis vector, so a linear rollout yields its tableau."""

    def __init__(self):
        self.inputs, self.taus = [], []

    def __call__(self, x, sigma, labels=None):
        self.inputs.append(x.detach().double().flatten().clone())
        self.taus.append(float(torch.as_tensor(sigma).flatten()[0]))
        e = torch.zeros_like(x)
        e.view(-1)[len(self.inputs)] = 1.0
        return e


def tableau_from_records(rec, out, n):
    U = torch.stack(rec.inputs[:n]).cpu().numpy()
    yv = out.detach().double().flatten().cpu().numpy()
    a = np.concatenate([U[:, 0], yv[:1]])
    B = np.concatenate([U[:, 1:], yv[None, 1:]])
    return a, B, np.array(rec.taus[:n])


class ArmGS:
    """Official GS (gas_edm2.build, order N) with the input feed y_0 = alpha(t'_0) 80 z (so ours is contained); official = Adam 1e-3 + clip 1.0, else our lrs."""

    def __init__(self, gs, official):
        self.gs, self.n = gs, gs.steps
        self.params = gs.parameters()
        others = [p for p in self.params if p is not gs.mu_logit]
        self.groups = [{'params': self.params, 'lr': 1e-3}] if official else [{'params': [gs.mu_logit], 'lr': 0.05}, {'params': others, 'lr': 0.02}]
        self.clip = 1.0 if official else None
        self.n_raw = sum(p.numel() for p in self.params)
        self.n_free = self.n * (self.n + 1) // 2 + 2 * self.n

    def feed(self):
        t = self.gs.solver.get_time_steps()
        return self.gs.model.s(t[0] + self.gs.t_couple[0]) * SMAX

    def rollout(self, ctx, noise, labels, grad=False):
        return self.gs.student_sampler_fn(noise * self.feed(), condition=labels)[0]

    @torch.no_grad()
    def tableau(self):
        rec, orig = Recorder(), self.gs.model.model
        e0 = torch.zeros(1, self.n + 1, 1, 1, dtype=torch.float64, device=DEV)
        e0[0, 0] = 1.0
        self.gs.model.model = rec
        try:
            out = self.gs.student_sampler_fn(e0 * self.feed().double(), condition=None)[0]
        finally:
            self.gs.model.model = orig
        return tableau_from_records(rec, out, self.n)


@torch.no_grad()
def ours_tableau(sig, C, xi=None):
    n = len(sig) - 1
    rn, rg = Recorder(), Recorder()
    e0 = torch.zeros(1, n + 1, 1, 1, dtype=torch.float64, device=DEV)
    e0[0, 0] = 1.0
    out = oc.rollout(rn, rg, 1.4, e0, None, sig, C, xi)
    return tableau_from_records(rn, out, n)


def gs_from_tableau(ctx, a, B, tau):
    """Inverse map tableau -> official GS (default grid, t_couple from tau, per-step min-norm solve of the coefficient diffs)."""
    n = len(tau)
    gs = ce.ge.build(ctx, n, 'GS')
    vp = ce.VP(gs.model)
    Tf = gs.solver.get_time_steps().detach()
    T = [float(v) for v in Tf.double()]
    gs.t_couple.data.copy_(torch.tensor([vp.t_of_sigma(float(tau[k])) - T[k] for k in range(n)], dtype=torch.float32, device=DEV))
    Tp = [float(v) for v in (Tf[:n] + gs.t_couple.detach()).double()]
    A = [(1 - vp.std(T[j]) / vp.std(Tp[j])) / vp.alpha(T[j]) for j in range(n)]
    Bc = [vp.std(T[j]) * vp.alpha(Tp[j]) / (vp.std(Tp[j]) * vp.alpha(T[j])) for j in range(n)]
    beta = [vp.alpha(t) for t in Tp] + [1.0]
    Y = [torch.zeros(n + 1, dtype=torch.float64, device=DEV)]
    Y[0][0] = beta[0] * a[0]
    sol, worst = gs.solver, 0.0
    with torch.no_grad():
        for k in range(n):
            m = k + 1
            P = torch.zeros(n + 1, 2 * m, dtype=torch.float64, device=DEV)
            for j in range(m):
                P[:, j] = Y[j]
                P[:, m + j] = A[j] * Y[j]
                P[1 + j, m + j] += Bc[j]
            E = torch.eye(2 * m, dtype=torch.float64, device=DEV)
            ys, ds = [E[j] for j in range(m)], [E[m + j] for j in range(m)]
            params = [getattr(gs, f'c{i}_diff') for i in range(1, m + 1)] + [getattr(gs, f'a{i}_diff') for i in range(1, m + 1)]
            for q in params:
                q.data[k] = 0.0
            sol.params_step = k
            base = sol.solver_update(ys[k], ds, [Tf[j] for j in range(m)], Tf[k + 1], order=m, x_prev_list=ys).double()
            cols = []
            for q in params:
                q.data[k] = 1.0
                sol.params_step = k
                cols.append(sol.solver_update(ys[k], ds, [Tf[j] for j in range(m)], Tf[k + 1], order=m, x_prev_list=ys).double() - base)
                q.data[k] = 0.0
            M = torch.stack(cols, 1)
            tgt = torch.zeros(n + 1, dtype=torch.float64, device=DEV)
            tgt[0] = a[k + 1]
            tgt[1:k + 2] = torch.tensor(B[k + 1, :k + 1], dtype=torch.float64, device=DEV)
            tgt = beta[k + 1] * tgt
            theta = torch.linalg.pinv(P @ M) @ (tgt - P @ base)
            Y.append(P @ (M @ theta + base))
            worst = max(worst, float((Y[-1] - tgt).abs().max()))
            for q, v in zip(params, theta):
                q.data[k] = float(v)
    sol.params_step = 0
    return ArmGS(gs, True), worst


def make_arm(ctx, arm, n, dtype=torch.float32, a_n=None):
    if arm in ('A2', 'A2o'):
        gs, _, _ = ce.gs_from_ours(ctx, oc.rho_sigmas(n), torch.zeros(n, n), None)
        return ArmGS(gs, arm == 'A2')
    if arm in E6:
        return Tableau(*ddim_tableau(n), CONS['A4no2'], dtype, **E6[arm])
    if arm == 'A4no2s':
        return Tableau(*ddim_tableau(n), CONS['A4no2'], dtype, free_start=True)
    if a_n is not None:
        assert arm == 'A4no2'
        return Tableau(*ddim_tableau(n), CONS['A4all'], dtype, a_n=a_n)
    return Tableau(*ddim_tableau(n), CONS[arm], dtype, softmax_sched=arm == 'A4sm')


def rel(a, b):
    return float((a - b).norm() / b.norm())


@torch.no_grad()
def batched(fn, noise, labels, bs=16):
    return torch.cat([fn(noise[i:i + bs], labels[i:i + bs]) for i in range(0, len(noise), bs)])


def a2_random(ctx, n, g, noise, labels):
    """Random GS parameters -> extracted tableau -> A3 rollout; draws with a_k <= 0 are outside A3's log-a domain and are redrawn (counted)."""
    r, rejected = {}, []
    for attempt in range(50):
        A2 = make_arm(ctx, 'A2', n)
        with torch.no_grad():
            for p in A2.params:
                p.add_(torch.randn(p.shape, generator=g).to(DEV) * (0.3 if p is A2.gs.mu_logit else 0.05))
            T = A2.gs.solver.get_time_steps()[:n]
            A2.gs.t_couple.add_(0.05 * T * torch.randn(n, generator=g).to(DEV))
        tab = A2.tableau()
        if np.all(np.isfinite(tab[0])) and tab[0].min() > 0 and tab[2].min() > 0:
            break
        rejected.append(float(np.nanmin(tab[0])))
    A3 = Tableau(*tab, (), torch.float64)
    r['A2rand_draws_rejected_min_a'] = rejected
    r['A2rand_tableau_a'] = tab[0].tolist()
    r['A2rand_to_A3_build_maxabs'] = max(float(np.abs(x - y).max()) for x, y in zip(A3.tableau(), tab))
    r['A2rand_vs_A3_rel'] = rel(batched(lambda z, l: A3.rollout(ctx, z, l), noise, labels), batched(lambda z, l: A2.rollout(ctx, z, l), noise, labels))
    return r


def check_a2():
    ctx = oc.load_ctx(DEV, dino=False)
    for m in (ctx['net'], ctx['gnet']):
        m.use_fp16 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    noise, labels = oc.seed_inputs(ctx['net'], list(range(2000000, 2000064)))
    g = torch.Generator().manual_seed(1)
    res = {f'N{n}': a2_random(ctx, n, g, noise, labels) for n in (4, 6)}
    json.dump(res, open(ST / 'check_a2rand.json', 'w'), indent=1)
    print(json.dumps(res), flush=True)


def check():
    """fp32 nets: identical initial rollouts across arms; A2 <-> A3 equivalence for random parameters; A1 <-> A4all equivalence; then fp16 timing."""
    ctx = oc.load_ctx(DEV)
    for m in (ctx['net'], ctx['gnet']):
        assert hasattr(m, 'use_fp16')
        m.use_fp16 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    noise, labels = oc.seed_inputs(ctx['net'], list(range(2000000, 2000064)))
    g = torch.Generator().manual_seed(0)
    rn = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64).numpy()
    res = {}
    for n in (4, 6):
        r = res[f'N{n}'] = {}
        sig = torch.tensor(oc.rho_sigmas(n), dtype=torch.float32, device=DEV)
        ref = batched(lambda z, l: oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], z, l, sig, torch.zeros(n, n, device=DEV)), noise, labels)
        r['A1_rerun_rel'] = rel(batched(lambda z, l: oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], z, l, sig, torch.zeros(n, n, device=DEV)), noise, labels), ref)
        t0 = ddim_tableau(n)
        r['A1_tableau_vs_analytic_maxabs'] = max(float(np.abs(x - y).max()) for x, y in zip(ours_tableau(sig.double(), torch.zeros(n, n, dtype=torch.float64, device=DEV)), t0))
        for arm in ARMS:
            A = make_arm(ctx, arm, n, torch.float64)
            r[f'{arm}_init_rel'] = rel(batched(lambda z, l: A.rollout(ctx, z, l), noise, labels), ref)
            r[f'{arm}_init_tableau_maxabs'] = max(float(np.abs(x - y).max()) for x, y in zip(A.tableau(), t0))
        r.update(a2_random(ctx, n, g, noise, labels))
        a, B, tau = ddim_tableau(n)
        a[1:] *= np.exp(0.1 * rn(n))
        tau = tau * np.exp(0.1 * rn(n))
        B = B + 0.05 * np.tril(rn(n + 1, n), -1)
        A3r = Tableau(a, B, tau, (), torch.float64)
        G2, worst = gs_from_tableau(ctx, a, B, tau)
        r['A3rand_to_A2_solve_maxerr'] = worst
        r['A3rand_A2_roundtrip_tableau_maxabs'] = max(float(np.abs(x - y).max()) for x, y in zip(G2.tableau(), (a, B, tau)))
        r['A3rand_vs_A2_rel'] = rel(batched(lambda z, l: G2.rollout(ctx, z, l), noise, labels), batched(lambda z, l: A3r.rollout(ctx, z, l), noise, labels))
        w1 = torch.tensor(np.log(np.diff(-np.log(oc.rho_sigmas(n))) / np.log(SMAX / SMIN)) + 0.3 * rn(n), device=DEV)
        C1 = torch.tensor(0.3 * np.tril(rn(n, n), -1), device=DEV)
        s1 = oc.sigmas_from_w(w1)
        tab1 = ours_tableau(s1, C1)
        A4 = Tableau(*tab1, (1, 2, 3), torch.float64)
        r['A1rand_c1c2c3_residuals'] = [float(np.abs(tab1[1].sum(1)[1:] - (1 - tab1[0][1:] / SMAX)).max()), abs(float(tab1[0][-1]) - SMIN), float(np.abs(tab1[2] - tab1[0][:n]).max())]
        r['A1rand_to_A4all_build_maxabs'] = max(float(np.abs(x - y).max()) for x, y in zip(A4.tableau(), tab1))
        r['A1rand_vs_A4all_rel'] = rel(batched(lambda z, l: A4.rollout(ctx, z, l), noise, labels),
                                       batched(lambda z, l: oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], z, l, s1.float(), C1.float()), noise, labels))
        print(json.dumps({f'N{n}': r}), flush=True)
    for m in (ctx['net'], ctx['gnet']):
        m.use_fp16 = True
    torch.backends.cudnn.allow_tf32 = True
    bank = torch.load(oc.REFS / 'bank.pt')['feats'].to(DEV)
    for arm in ('A2', 'A4all'):
        A = make_arm(ctx, arm, 6)
        opt = torch.optim.Adam(A.groups)
        torch.cuda.reset_peak_memory_stats()
        for it in range(4):
            if it == 1:
                torch.cuda.synchronize()
                t1 = time.time()
            opt.zero_grad(set_to_none=True)
            oc.mmd2(ctx['feat'](A.rollout(ctx, noise[:32], labels[:32], grad=True), grad=True), bank).backward()
            opt.step()
        torch.cuda.synchronize()
        res[f'time_{arm}_N6'] = dict(s_per_iter=(time.time() - t1) / 3, peak_gb=torch.cuda.max_memory_allocated() / 2**30)
    json.dump(res, open(ST / 'check.json', 'w'), indent=1)
    print(json.dumps(res), flush=True)


def chunked_grad_loss(ctx, A, noise, labels, bank, patch, norm, chunk=32):
    """Exact gradient of the full-batch MMD: features no-grad at full batch, fp64 dJ/dfeat, then backprop per chunk."""
    with torch.no_grad():
        fe = torch.cat([ctx['feat'](A.rollout(ctx, noise[i:i + chunk], labels[i:i + chunk]), patch=patch) for i in range(0, len(noise), chunk)])
    fd = fe.double().requires_grad_(True)
    J = oc.mmd2(fd, bank.double()) / norm
    g = torch.autograd.grad(J, fd)[0].float()
    for i in range(0, len(noise), chunk):
        ctx['feat'](A.rollout(ctx, noise[i:i + chunk], labels[i:i + chunk], grad=True), grad=True, chunk=2, patch=patch).backward(g[i:i + chunk])
    return J.detach()


def evaluate(ctx, A, split, bank, terms, batch=64, patch=False):
    noise, labels, ref = split
    with torch.no_grad():
        z = torch.cat([A.rollout(ctx, noise[i:i + batch], labels[i:i + batch]) for i in range(0, len(noise), batch)])
    out = {'mmd': float(oc.mmd2(ctx['feat'](z, patch=patch), bank))}
    if 'mse' in terms:
        out['mse'] = float((z - ref).pow(2).mean())
    return out


def save_ckpt(A, ema, it, d):
    """Raw and EMA tableaux (a, B, tau) at iteration it, as <d>/it<NNNN>_{raw,ema}.json."""
    d.mkdir(parents=True, exist_ok=True)
    for tag, vals in (('raw', [p.detach().clone() for p in A.params]), ('ema', ema)):
        if vals is not None:
            a, B, tau = tableau_at(A, vals)
            json.dump(dict(it=it, variant=tag, a=a.tolist(), B=B.tolist(), tau=tau.tolist(), raw_params=[v.cpu().tolist() for v in vals]), open(d / f'it{it:04d}_{tag}.json', 'w'))


def tableau_at(A, vals):
    """Tableau of A with its free params temporarily set to vals."""
    cur = [p.detach().clone() for p in A.params]
    with torch.no_grad():
        for p, v in zip(A.params, vals):
            p.copy_(v)
    tab = A.tableau()
    with torch.no_grad():
        for p, v in zip(A.params, cur):
            p.copy_(v)
    return tab


def design(arm, n, seed, budget_s=1500.0, mb=32, val_every_s=120.0, objective='mmd', variants=False, name=None, ctl_dir=CTL, ema_decay=0.95, a_n=None, grad_chunk=0, max_iters=0, ckpt_every=0):
    t_start = time.time()
    name = name or f'st_{arm}_N{n}_s{seed}'
    patch = objective == 'mmd_patch'
    use_mse = objective == 'mse'
    terms = ['mse'] if use_mse else []
    torch.manual_seed(seed)
    ctx = oc.load_ctx(DEV)
    torch.cuda.reset_peak_memory_stats()
    cal = de.load_split(ctx, str(oc.REFS), 'calib')
    val = de.load_split(ctx, str(oc.REFS), 'val')
    bank = de.patch_bank(ctx, str(oc.REFS)) if patch else torch.load(oc.REFS / 'bank.pt')['feats'].to(DEV)
    A = make_arm(ctx, arm, n, a_n=a_n)
    opt = torch.optim.Adam(A.groups)
    metric = 'mse' if use_mse else 'mmd'
    v0 = evaluate(ctx, A, val, bank, terms, patch=patch)[metric]
    norm = max(abs(v0), 1e-12)
    snap = lambda: [p.detach().clone() for p in A.params]
    best = (v0, snap(), 0)
    log = [(0, None, v0, 0.0)]
    print(f'{name} init val mmd={v0:.6g} n_raw={A.n_raw} n_free={A.n_free}', flush=True)
    gen = torch.Generator().manual_seed(seed)
    ema = None
    t0, it, t_train, t_last = time.time(), 0, 0.0, time.time()
    while (it < max_iters) if max_iters else (time.time() - t0 < budget_s):
        t1 = time.time()
        idx = torch.randperm(len(cal[0]), generator=gen)[:mb].to(DEV)
        opt.zero_grad(set_to_none=True)
        if grad_chunk:
            loss = chunked_grad_loss(ctx, A, cal[0][idx], cal[1][idx], bank, patch, norm, grad_chunk)
        else:
            try:
                z = A.rollout(ctx, cal[0][idx], cal[1][idx], grad=True)
                loss = ((z - cal[2][idx]).pow(2).mean() if use_mse else oc.mmd2(ctx['feat'](z, grad=True, chunk=2, patch=patch), bank)) / norm
                loss.backward()
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                z = loss = None
                torch.cuda.empty_cache()
                grad_chunk = 32
                print(f'{name} OOM at mb={mb}: switching to chunked exact-gradient path (chunk 32)', flush=True)
                loss = chunked_grad_loss(ctx, A, cal[0][idx], cal[1][idx], bank, patch, norm, grad_chunk)
        if A.clip:
            torch.nn.utils.clip_grad_norm_(A.params, A.clip)
        opt.step()
        if variants:
            cur = [p.detach().clone() for p in A.params]
            ema = cur if ema is None else [ema_decay * e + (1 - ema_decay) * c for e, c in zip(ema, cur)]
        torch.cuda.synchronize()
        t_train += time.time() - t1
        it += 1
        if ckpt_every and (it % ckpt_every == 0 or it == max_iters):
            save_ckpt(A, ema, it, Path(ctl_dir) / f'{name}_ckpt')
        if time.time() - t_last >= val_every_s or (it == max_iters if max_iters else time.time() - t0 >= budget_s):
            t_last = time.time()
            v = evaluate(ctx, A, val, bank, terms, patch=patch)[metric]
            log.append((it, float(loss), v, time.time() - t0))
            print(f'{name} it={it} loss={float(loss):.4f} val mmd={v:.6g} s/iter={t_train / it:.2f} peak_GB={torch.cuda.max_memory_allocated() / 2**30:.1f} {time.time() - t0:.0f}s', flush=True)
            if v < best[0]:
                best = (v, snap(), it)
    vbest, ps, best_it = best
    last = A.tableau() if arm == 'A4sm' or variants else None
    ema_tab = tableau_at(A, ema) if variants else None
    with torch.no_grad():
        for p, v in zip(A.params, ps):
            p.copy_(v)
    test = evaluate(ctx, A, de.load_split(ctx, str(oc.REFS), 'test'), bank, ['mse'], patch=patch)
    a, B, tau = A.tableau()
    gpu_min = (time.time() - t_start) / 60
    res = dict(name=name, method=f'ours_{name}' if name != f'st_{arm}_N{n}_s{seed}' else f'ours_st_{arm}_N{n}_s{seed}', arm=arm, n=n, seed=seed, constraints=list(CONS.get(arm, CONS['A4no2'] if arm == 'A4no2s' or arm in E6 else ())) if a_n is None else [1, 2, 3], a_n_fixed=a_n, free_start=arm == 'A4no2s', init='ddim (EDM rho-7, C = 0) in the arm coordinates',
               objective=objective, grad_chunk=grad_chunk, ema_decay=ema_decay if variants else None, mb=mb, groups=[g['lr'] for g in A.groups], clip=A.clip, budget_s=budget_s, iters=it, best_it=best_it, val_init=v0, val_best=vbest,
               s_per_iter=t_train / max(it, 1), peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30, n_raw=A.n_raw, n_free=A.n_free, a=a.tolist(), B=B.tolist(), tau=tau.tolist(),
               raw_params=[p.detach().cpu().tolist() for p in A.params], test_mse=test['mse'], test_mmd=test['mmd'], gpu_min=gpu_min, log=log)
    ctl_dir = Path(ctl_dir)
    ctl_dir.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(ctl_dir / f'{name}.json', 'w'), indent=1)
    for tag, tab in (('final', last), ('ema', ema_tab)):
        if tab is not None:
            json.dump(dict(res, name=f'{name}_{tag}', method=f'{res["method"]}_{tag}', variant=tag, test_mmd=None, a=tab[0].tolist(), B=tab[1].tolist(), tau=tab[2].tolist()), open(ctl_dir / f'{name}_{tag}.json', 'w'), indent=1)
    print(f"{name} best_it={best_it}/{it} val mmd {v0:.6g}->{vbest:.6g} test_mmd={test['mmd']:.5g} a={[round(v, 4) for v in a]} tau={[round(v, 4) for v in tau]} gpu_min={gpu_min:.1f}", flush=True)


def run_shard(name, shard, nshards, num_images=50000, batch=64, seed_start=0, ctl_dir=CTL, results=X / 'results.jsonl', suffix=''):
    p = json.load(open(Path(ctl_dir) / f'{name}.json'))
    per = num_images // nshards
    seeds = list(range(seed_start + shard * per, seed_start + (shard + 1) * per))
    out = X / 'feats' / f'{name}{suffix}_shard{shard}.npz'
    t0 = time.time()
    net, gnet, encoder, guidance = ec.load_nets(oc.PRESET)
    a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device=DEV) for k in ('a', 'B', 'tau'))
    hook = lambda net, noise, labels, gnet, guidance, randn_like: tab_rollout(net, gnet, guidance, noise, labels, a, B, tau)
    stats = ec.StreamStats()
    for i in range(0, len(seeds), batch):
        lat, _ = ec.sample(hook, net, gnet, seeds[i:i + batch], guidance)
        stats.update(ec.decode(encoder, lat))
        if (i // batch) % 20 == 0:
            print(f'{name} shard {shard}: {stats.n}/{len(seeds)} {time.time() - t0:.0f}s', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    stats.save(str(out) + '.tmp.npz')
    os.replace(str(out) + '.tmp.npz', out)
    feats = [X / 'feats' / f'{name}{suffix}_shard{i}.npz' for i in range(nshards)]
    if not all(f.exists() for f in feats):
        return
    try:
        os.mkdir(X / 'feats' / f'{name}{suffix}_merge.lock')
    except FileExistsError:
        return
    res = ec.metrics(ec.merge_shards(feats))
    row = dict(method=p['method'] + suffix, nfe=p['n'], fid=float(res['fid']), fd_dinov2=float(res['fd_dinov2']), n=num_images, seeds=f'{seed_start}-{seed_start + num_images - 1}', arm=p['arm'],
               variant=p.get('variant'), sigma_N=float(p['a'][-1]),
               constraints=p['constraints'], schedule='tableau (a, B, tau) exported from the arm; init DDIM on EDM rho-7', source='ours (structure study)', guidance=oc.GUIDANCE_NOTE,
               gpu_min=p['gpu_min'], objective=p.get('objective', 'mmd'), budget_s=p['budget_s'], iters=p['iters'], best_it=p['best_it'], val_best=p['val_best'], test_mmd_bank=p['test_mmd'],
               n_free=p['n_free'], n_raw=p['n_raw'], control=str(Path(ctl_dir) / f'{name}.json'), code='structure/scripts/structure.py; FID/FD-DINOv2 via edm2_common.StreamStats')
    with open(results, 'a') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)
    for f in feats:
        os.remove(f)


def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [json.loads(l) for l in open(X / 'results.jsonl') if l.strip()]
    have = {r.get('method') for r in rows}
    with open(X / 'results.jsonl', 'a') as f:
        for n in (4, 6):
            for s in SEEDS:
                src = next((r for r in rows if r.get('method') == f'as_full_N{n}_s{s}'), None)
                if src and f'ours_st_A1_N{n}_s{s}' not in have:
                    f.write(json.dumps(dict(src, method=f'ours_st_A1_N{n}_s{s}', arm='A1', notes=f'reused from as_full_N{n}_s{s} (same DDIM init, objective, data, budget)')) + '\n')
    fid = {r.get('method'): r for r in (json.loads(l) for l in open(X / 'results.jsonl') if l.strip())}
    out, lines = {}, ['| arm | N | free params | val MMD best (x1e-5) | iters | FID-50k | FD-DINOv2 |', '|---|---|---|---|---|---|---|']
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for col, n in enumerate((4, 6)):
        for arm in ['A1'] + ARMS:
            per = []
            for s in SEEDS:
                p = CTL / f'st_{arm}_N{n}_s{s}.json' if arm != 'A1' else X / 'controls' / f'as_full_N{n}_s{s}.json'
                if not p.exists():
                    continue
                c = json.load(open(p))
                r = fid.get(f'ours_st_{arm}_N{n}_s{s}', {})
                per.append(dict(seed=s, val_init=c['val_init'], val_best=c['val_best'], iters=c['iters'], best_it=c['best_it'], gpu_min=c['gpu_min'],
                                n_free=c.get('n_free', n - 1 + n * (n - 1) // 2), a_min=min(c['a']) if 'a' in c else None, fid=r.get('fid'), fd_dinov2=r.get('fd_dinov2'), log=c['log']))
            if not per:
                continue
            ms = lambda k: (float(np.mean([q[k] for q in per])), float(np.std([q[k] for q in per]))) if all(q[k] is not None for q in per) else None
            out[f'{arm}_N{n}'] = dict(seeds=per, val_best=ms('val_best'), fid=ms('fid'), fd_dinov2=ms('fd_dinov2'), iters=ms('iters'))
            f3 = lambda v, sc=1.0: 'pending' if v is None else f'{v[0] * sc:.2f} +- {v[1] * sc:.2f}'
            lines.append(f"| {arm} | {n} | {per[0]['n_free']} | {f3(ms('val_best'), 1e5)} | {ms('iters')[0]:.0f} | {f3(ms('fid'))} | {f3(ms('fd_dinov2'))} |")
            for q in per:
                L = [e for e in q['log']]
                kw = dict(color=f'C{(["A1"] + ARMS).index(arm)}', alpha=0.7, label=arm if q is per[0] else None)
                ax[0, col].plot([e[3] for e in L], [e[2] / q['val_init'] for e in L], **kw)
                ax[1, col].plot([e[0] for e in L], [e[2] / q['val_init'] for e in L], **kw)
        for row, xl in enumerate(('wall clock [s]', 'iteration')):
            ax[row, col].set(yscale='log', xlabel=xl, ylabel='val MMD / init', title=f'N={n}')
            ax[row, col].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ST / 'figs' / 'convergence.png', dpi=120)
    json.dump(out, open(ST / 'results.json', 'w'), indent=1)
    rd = (ST / 'README.md').read_text().split('<!-- results -->')[0]
    (ST / 'README.md').write_text(rd + '<!-- results -->\n## Results (auto, structure.py report)\n' + '\n'.join(lines) + '\n\nConvergence: figs/convergence.png\n')
    print('\n'.join(lines), flush=True)


def sbatch(name, minutes, cmd, dep=None, gpu=True):
    log = ST / 'logs' / f'{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}',
            f'--job-name={name}', f'--output={log}', f'--error={log}', '--kill-on-invalid-dep=yes'] + (['--gres=gpu:1'] if gpu else [])
    if dep:
        args.append(f'--dependency={dep}')
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def submit():
    t = json.load(open(X / 'logs' / 'ours_sanity.json'))
    jobs, lines = [], []
    for n in (4, 6):
        per1k = n * t['guided_call_s_per_1k_imgs'] + t['decode_s_per_1k'] + 5
        total = 50 * per1k / 60
        k = max(1, math.ceil(total / 26.0))
        ew = math.ceil(1.3 * (total / k + 0.75) + 2)
        for arm in ARMS:
            for s in SEEDS:
                name = f'st_{arm}_N{n}_s{s}'
                d = sbatch(name, 36, f'{PY} {SCRIPT} design --arm {arm} --n {n} --seed {s}')
                sh = [sbatch(f'{name}_ev{i}', ew, f'{PY} {SCRIPT} shard --name {name} --shard {i} --nshards {k}', f'afterok:{d}') for i in range(k)]
                jobs += [d] + sh
                lines.append(f'{name}: design {d} evals {" ".join(sh)}')
    rep = sbatch('st_report', 65, f'{PY} {SCRIPT} report', 'afterany:' + ':'.join(jobs), gpu=False)
    jobs.append(rep)
    lines.append(f'report {rep}')
    (ST / 'logs' / 'jobs.txt').write_text('\n'.join(lines) + '\n' + ' '.join(jobs) + '\n')
    print(' '.join(jobs))


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['check', 'check_a2', 'design', 'shard', 'report', 'submit'])
    pa.add_argument('--arm')
    pa.add_argument('--n', type=int)
    pa.add_argument('--seed', type=int, default=123)
    pa.add_argument('--name')
    pa.add_argument('--shard', type=int)
    pa.add_argument('--nshards', type=int)
    pa.add_argument('--objective', default='mmd', choices=['mmd', 'mmd_patch', 'mse'])
    pa.add_argument('--variants', action='store_true')
    pa.add_argument('--ctl-dir', default=str(CTL))
    pa.add_argument('--results', default=str(X / 'results.jsonl'))
    pa.add_argument('--num-images', type=int, default=50000)
    pa.add_argument('--seed-start', type=int, default=0)
    pa.add_argument('--suffix', default='')
    pa.add_argument('--a-n', type=float, default=None)
    pa.add_argument('--mb', type=int, default=32)
    pa.add_argument('--max-iters', type=int, default=0)
    pa.add_argument('--ckpt-every', type=int, default=0)
    a = pa.parse_args()
    if a.cmd == 'check':
        check()
    elif a.cmd == 'check_a2':
        check_a2()
    elif a.cmd == 'design':
        design(a.arm, a.n, a.seed, objective=a.objective, variants=a.variants, name=a.name, ctl_dir=a.ctl_dir, a_n=a.a_n, mb=a.mb, max_iters=a.max_iters, ckpt_every=a.ckpt_every)
    elif a.cmd == 'shard':
        run_shard(a.name, a.shard, a.nshards, a.num_images, seed_start=a.seed_start, ctl_dir=a.ctl_dir, results=a.results, suffix=a.suffix)
    elif a.cmd == 'report':
        report()
    else:
        submit()


if __name__ == '__main__':
    main()
