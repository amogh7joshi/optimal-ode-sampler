"""Ours (EDM2 data-prediction Adams form, oc_edm2.rollout) vs official GS (GAS generalized_solver.py via gas_edm2.build) and the DSS EDM2 port (learned_edm2.dss_converted).
Exact conversions ours -> GS (order N) and ours -> DSS (unmasked); residuals and least-squares fits where inclusion fails."""
import json
import math
import sys
import time
from functools import partial

R = '.'
sys.path.insert(0, f'{R}/edm2_img512/scripts')

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

import oc_edm2 as oc
import gas_edm2 as ge
import learned_edm2 as le
import solvers_edm2 as se

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEV = 'cuda'
OUT = f'{R}/formulations/results_edm2.json'
FIT_CAP_S = 50.0


def rel(a, b):
    return float((a - b).norm() / b.norm())


def batched(fn, noise, labels, bs=16):
    with torch.no_grad():
        return torch.cat([fn(noise[i:i + bs], labels[i:i + bs]) for i in range(0, len(noise), bs)])


def ours(ctx, noise, labels, sig, C, xi, grad=False):
    return oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], noise, labels, sig, C, xi=xi, grad=grad)


def ours_w(ctx, noise, labels, w, C, xi, grad=False):
    return oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], noise, labels, oc.sigmas_from_w(w), C, xi=xi, grad=grad)


def gs_run(gs, noise, labels, feed):
    return gs.student_sampler_fn(noise * feed, condition=labels)[0]


def dss_port(den, noise, labels, dt, C, masked, grad=False):
    """Literal learned_edm2.DSSSource.forward update (masked=True) / dss_converted (masked=False)."""
    n = len(dt)
    x = noise * le.SMAX
    u = torch.ones((), device=x.device)
    preds = []
    for i in range(n):
        u_next = (u - dt[i]).clamp(min=0)
        sg, sn = le.sigma_of_u(u), le.sigma_of_u(u_next)
        x0 = checkpoint(den, x, sg.expand(x.shape[0]), labels, use_reentrant=False) if grad else den(x, sg.expand(x.shape[0]), labels)
        preds.append(x0)
        mix, used = 0.0, 0.0
        for j in range(i):
            if masked and n <= 6 and i >= n - 2 and j != i - 1:
                continue
            mix = mix + C[i, j] * preds[j]
            used = used + C[i, j]
        mix = mix + (1 - used) * x0
        x = (sn / sg) * x + (1 - sn / sg) * mix
        u = u_next
    return x


def u_of_sigma(s):
    a, b = le.SMIN ** (1 / le.RHO), le.SMAX ** (1 / le.RHO)
    return (s ** (1 / le.RHO) - a) / (b - a)


class VP:
    """GAS EDMModel VP schedule in float64: alpha(t) = s(t), sigma_vp = sqrt(1 - alpha^2), sigma_edm = sigma_vp / alpha."""

    def __init__(self, model):
        self.bd, self.bm = float(model.vp_beta_d), float(model.vp_beta_min)

    def t_of_sigma(self, s):
        return (-self.bm + math.sqrt(self.bm ** 2 + 2 * self.bd * math.log1p(s * s))) / self.bd

    def alpha(self, t):
        return math.exp(-0.25 * t * t * self.bd - 0.5 * t * self.bm)

    def std(self, t):
        return math.sqrt(1.0 - self.alpha(t) ** 2)


def gs_from_ours(ctx, sig, C, xi):
    """Official GS (order N) whose rollout equals ours: grid at our sigmas, t_couple = our xi shift, coefficients solved step by step from the update's linear map."""
    n = len(sig) - 1
    gs = ge.build(ctx, n, 'GS')
    vp = VP(gs.model)
    sd = [float(v) for v in sig]
    td = [vp.t_of_sigma(s) for s in sd]
    td[0], td[-1] = 1.0, ge.T_EPS
    gs.mu_logit.data.copy_(gs.get_inv_t_steps(torch.tensor(td[::-1], dtype=torch.float32)).to(DEV))
    Tf = gs.solver.get_time_steps().detach()
    T = [float(v) for v in Tf.double()]
    xs = [0.0] * n if xi is None else [float(v) for v in xi]
    gs.t_couple.data.copy_(torch.tensor([vp.t_of_sigma(sd[k] * math.exp(xs[k])) - T[k] for k in range(n)], dtype=torch.float32, device=DEV))
    Tp = [float(v) for v in (Tf[:n] + gs.t_couple.detach()).double()]
    A = [(1 - vp.std(T[j]) / vp.std(Tp[j])) / vp.alpha(T[j]) for j in range(n)]
    B = [vp.std(T[j]) * vp.alpha(Tp[j]) / (vp.std(Tp[j]) * vp.alpha(T[j])) for j in range(n)]
    beta = [vp.alpha(t) for t in Tp] + [1.0]
    Cd = C.double().cpu().numpy()
    sol = gs.solver
    worst = 0.0
    with torch.no_grad():
        for k in range(n):
            m = k + 1
            r = sd[k + 1] / sd[k]
            W = list(Cd[k, :k]) + [1.0 - Cd[k, :k].sum()]
            tgt = np.zeros(2 * m)
            for j in range(m):
                tgt[m + j] = beta[k + 1] * (1 - r) * W[j] / B[j]
                tgt[j] = -beta[k + 1] * (1 - r) * W[j] * A[j] / B[j]
            tgt[k] += beta[k + 1] * r / beta[k]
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
            theta = torch.linalg.solve(M, torch.tensor(tgt, device=DEV) - base)
            worst = max(worst, float((M @ theta + base - torch.tensor(tgt, device=DEV)).abs().max()))
            for q, v in zip(params, theta):
                q.data[k] = float(v)
    sol.params_step = 0
    feed_ext = vp.alpha(Tp[0]) * sd[0]
    return gs, feed_ext, worst


def fit(params, loss_fn, lr):
    opt = torch.optim.Adam(params, lr=lr)
    t0, it, first, last = time.time(), 0, None, None
    while time.time() - t0 < FIT_CAP_S:
        loss = loss_fn()
        first = loss.item() if first is None else first
        last = loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
        it += 1
    return dict(fit_iters=it, fit_loss_first=first, fit_loss_last=last)


def gs_loss(gs, noise, labels, ref):
    return (gs.student_sampler_fn(noise, condition=labels)[0] - ref).square().mean()


def dss_loss(den, noise, labels, dtp, Cp, allowed, ref):
    return (dss_port(den, noise, labels, dtp, Cp * allowed, True, grad=True) - ref).square().mean()


def ours_loss(ctx, noise, labels, w, Cf, M, xi, ref):
    return (ours_w(ctx, noise, labels, w, Cf * M, xi, grad=True) - ref).square().mean()


def dss_allowed(n):
    a = torch.tril(torch.ones(n, n, device=DEV), -1)
    if n <= 6:
        for i in (n - 2, n - 1):
            a[i, :i - 1] = 0
    return a


def main():
    ctx = oc.load_ctx(dino=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    den = se.GuidedDenoiser(ctx['net'], ctx['gnet'], ctx['w'])
    noise, labels = oc.seed_inputs(ctx['net'], list(range(64)))
    res = {}
    refs = {}
    for name in ('mmd_N4', 'mmd_N6', 'mmdxi_N4', 'mmdxi_N6'):
        p = json.load(open(f'{R}/edm2_img512/controls/{name}.json'))
        n = p['n']
        sig = torch.tensor(p['sigmas'], dtype=torch.float32, device=DEV)
        C = torch.tensor(p['C'], dtype=torch.float32, device=DEV)
        xi = None if p.get('xi') is None else torch.tensor(p['xi'], dtype=torch.float32, device=DEV)
        ref = batched(partial(ours, ctx, sig=sig, C=C, xi=xi), noise, labels)
        refs[name] = ref
        gs, feed_ext, lin_err = gs_from_ours(ctx, sig, C, xi)
        with torch.no_grad():
            g_ext = batched(partial(gs_run, gs, feed=feed_ext), noise, labels)
            g_strict = batched(partial(gs_run, gs, feed=1.0), noise, labels)
        u = [u_of_sigma(float(s)) for s in p['sigmas']]
        dt = torch.tensor([u[k] - u[k + 1] for k in range(n)], dtype=torch.float32, device=DEV)
        d_un = batched(partial(dss_port, den, dt=dt, C=C, masked=False), noise, labels)
        d_m = batched(partial(dss_port, den, dt=dt, C=C, masked=True), noise, labels)
        res[name] = dict(n=n, xi0=None if xi is None else float(xi[0]), gs_linear_solve_max_err=lin_err, gs_feed_ext=feed_ext,
                         rel_gs_ext_feed=rel(g_ext, ref), rel_gs_strict_feed=rel(g_strict, ref),
                         rel_dss_unmasked=rel(d_un, ref), rel_dss_official_masked=rel(d_m, ref))
        if name == 'mmdxi_N4':
            gs.train()
            st = fit(gs.parameters(), partial(gs_loss, gs, noise[:16], labels[:16], ref[:16]), 1e-3)
            gs.eval()
            res[name]['gs_strict_fit'] = dict(st, rel=rel(batched(partial(gs_run, gs, feed=1.0), noise, labels), ref))
        if name in ('mmd_N4', 'mmd_N6'):
            al = dss_allowed(n)
            dtp, Cp = dt.clone().requires_grad_(True), (C * al).clone().requires_grad_(True)
            st = fit([dtp, Cp], partial(dss_loss, den, noise[:16], labels[:16], dtp, Cp, al, ref[:16]), 2e-3)
            res[name]['dss_masked_fit'] = dict(st, rel=rel(batched(partial(dss_port, den, dt=dtp.detach(), C=(Cp * al).detach(), masked=True), noise, labels), ref))
        print(name, res[name], flush=True)
        json.dump(res, open(OUT, 'w'), indent=1)
    base = json.load(open(f'{R}/edm2_img512/controls/mmdxi_N4.json'))
    M = oc.mask(4)
    gsb = ge.load_student(ctx, 'gas_B_N4')
    with torch.no_grad():
        tgt = batched(partial(gs_run, gsb, feed=1.0), noise, labels)
    w = torch.tensor(np.log(base['dt']), dtype=torch.float32, device=DEV).requires_grad_(True)
    Cf = torch.tensor(base['C'], dtype=torch.float32, device=DEV).requires_grad_(True)
    xi = torch.tensor(base['xi'], dtype=torch.float32, device=DEV).requires_grad_(True)
    rel0 = rel(batched(partial(ours_w, ctx, w=w.detach(), C=Cf.detach() * M, xi=xi.detach()), noise, labels), tgt)
    st = fit([w, Cf, xi], partial(ours_loss, ctx, noise[:16], labels[:16], w, Cf, M, xi, tgt[:16]), 3e-3)
    res['gas_B_N4_into_ours3xi'] = dict(st, rel_init=rel0, rel=rel(batched(partial(ours_w, ctx, w=w.detach(), C=Cf.detach() * M, xi=xi.detach()), noise, labels), tgt))
    print('gas_B_N4_into_ours3xi', res['gas_B_N4_into_ours3xi'], flush=True)
    d = json.load(open(f'{R}/edm2_img512/learned/dss_A_N4.json'))
    ddt, dC = torch.tensor(d['dt'], dtype=torch.float32, device=DEV), torch.tensor(d['C'], dtype=torch.float32, device=DEV)
    with torch.no_grad():
        tgt = batched(partial(dss_port, den, dt=ddt, C=dC, masked=True), noise, labels)
    u = [1.0]
    for v in d['dt']:
        u.append(max(0.0, u[-1] - v))
    sig = le.sigma_of_u(torch.tensor(u, dtype=torch.float32, device=DEV))
    mono = all(u[k + 1] < u[k] for k in range(4))
    entry = dict(u_path=u, monotone=mono, final_sigma=float(sig[-1]))
    if mono and u[-1] == 0.0:
        entry['rel_exact_conversion'] = rel(batched(partial(ours, ctx, sig=sig, C=dC * oc.mask(4), xi=None), noise, labels), tgt)
    res['dss_A_N4_into_ours3'] = entry
    print('dss_A_N4_into_ours3', entry, flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)


if __name__ == '__main__':
    main()
