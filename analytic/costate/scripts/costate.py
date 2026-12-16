"""Exploratory discrete-costate analysis on SiT-XL/2 (g1375c4): per-step costates for MSE and MMD terminal costs across Euler / MSE-optimised / MMD-optimised / Heun-reference solvers,
shared-covector propagation (objective vs dynamics), per-sample control projections; verification vs full-graph autograd and central FD. Modes: check | cov | bwd | analyze. Run from the repo root."""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
sys.path.insert(0, str(HERE.parents[2] / 'results/experiments/sit_xl2' / 'distribution' / 'scripts'))

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import sens_b
import oc_edm
import sit_common
import dist_common

DEV = 'cuda'
Z = Path('analytic/costate')
NREF = 100
SHARED = ('ref_mse', 'ref_mmd', 'rand', 'eul3_mse')
OWN = ('own_mse', 'own_mmd')
NS = (3, 5, 10)
LAT = (4, 32, 32)
DIM = 4 * 32 * 32


def solver_names():
    return [f'euler_N{n}' for n in (3, 5, 10, 20)] + [f'mse_N{n}' for n in NS] + [f'mmd_N{n}' for n in NS] + ['ref']


def fam(name):
    return 'ref' if name == 'ref' else name.split('_N')[0]


def nof(name):
    return NREF if name == 'ref' else int(name.split('_N')[1])


class Solver:
    """ms: x_{k+1} = x_k + h_k [sum_{j<k} C_kj v_j + (1 - sum_j C_kj) v_k] (ours3 mask); heun: uniform Heun (2 NFE/step), the high-accuracy reference."""

    def __init__(self, name):
        self.name = name
        if name == 'ref' or name.startswith('heun'):
            self.kind, self.n = 'heun', NREF if name == 'ref' else int(name[4:])
            self.dt, self.C = torch.full((self.n,), 1.0 / self.n, device=DEV), torch.zeros(self.n, self.n, device=DEV)
        elif name.startswith('euler'):
            self.kind, self.n = 'ms', nof(name)
            self.dt, self.C = torch.full((self.n,), 1.0 / self.n, device=DEV), torch.zeros(self.n, self.n, device=DEV)
        else:
            self.kind = 'ms'
            n, _, ctls, _ = sens_b.load_controls('sit', f'g1375c4_s_{fam(name)}_N{nof(name)}')
            w, C, _ = ctls['trained']
            self.n, self.dt, self.C = n, torch.softmax(w, 0), C
        self.t = torch.cat([torch.zeros(1, device=DEV), torch.cumsum(self.dt, 0)[:-1]])
        m = oc_edm.mask('ours3', self.n, device='cpu')
        self.idx = [(i, j) for i in range(self.n) for j in range(self.n) if m[i, j] > 0] if self.kind == 'ms' else []


def vel(net, x, tv, y):
    """Mirror of sit_common.velocity (g1375c4) with a per-sample time vector tv [b] that may carry grad."""
    cond, uncond = net.forward(torch.cat([x, x]), torch.cat([tv, tv]), torch.cat([y, torch.full_like(y, sit_common.NULL)])).chunk(2)
    return uncond + 1.375 * (cond - uncond)


def weights(C, i):
    return torch.cat([C[i, :i], (1.0 - C[i, :i].sum()).view(1)])


def fdot(a, b):
    return (a * b).flatten(-3).sum(-1)


def fnorm(a):
    return a.flatten(-3).norm(dim=-1)


def step(sol, net, i, x, vs, y):
    tv, h = sol.t[i].expand(len(x)), sol.dt[i]
    v = vel(net, x, tv, y)
    vs.append(v)
    if sol.kind == 'heun':
        return x + 0.5 * h * (v + vel(net, x + h * v, tv + h, y))
    return x + h * sum(w * vv for w, vv in zip(weights(sol.C, i), vs))


@torch.no_grad()
def forward(sol, net, x0, y):
    """States x_0..x_N and the stage-1 velocities v_k (the ms cache / Heun predictor velocity)."""
    xs, vs, x = [x0], [], x0
    for i in range(sol.n):
        x = step(sol, net, i, x, vs, y)
        xs.append(x)
    return xs, vs


@torch.no_grad()
def forward_from(sol, net, k, x, vs_prefix, y):
    vs = list(vs_prefix[:k])
    for i in range(k, sol.n):
        x = step(sol, net, i, x, vs, y)
    return x


def vjp_vel(net, x, t, y, cot):
    """cot [K, b, ...]: returns (J_x^T cot_c, d/dt_i <cot_c, v>) stacked over c; one forward graph, K backward passes."""
    b = x.shape[0]
    with torch.enable_grad():
        xg = x.detach().requires_grad_(True)
        tg = (t.expand(b) if t.dim() == 0 else t).detach().clone().requires_grad_(True)
        v = vel(net, xg, tg, y)
        gx, gt = [], []
        for c in range(cot.shape[0]):
            a, s = torch.autograd.grad(v, (xg, tg), cot[c], retain_graph=c < cot.shape[0] - 1)
            gx.append(a)
            gt.append(s)
    return torch.stack(gx), torch.stack(gt)


def backward(sol, net, xs, vs, y, L):
    """Discrete adjoint. L [K, b, ...] terminal covectors. Returns dict: lam [N+1, K, b, ...] (dJ/dx_k with the cached velocities held fixed), mu [N, K, b, ...] (final dJ/dv_j),
    cache [N+1, K, b, 2] (norm of the partial cache costate for v_{k-1}, v_{k-2} at boundary k), gt (dJ/dt_k), ghd (direct dJ/dh_k), gh (dJ/dh_m incl. t_k = sum_{m<k} h_m), gC."""
    n, K, b = sol.n, L.shape[0], L.shape[1]
    lam, lams = L.clone(), [None] * (n + 1)
    lams[n] = lam
    z = torch.zeros(K, b, n, device=DEV)
    gt, ghd, gC, cache = z.clone(), z.clone(), torch.zeros(K, b, len(sol.idx), device=DEV), torch.zeros(n + 1, K, b, 2, device=DEV)
    mu = [torch.zeros_like(L) for _ in range(n)]
    for k in reversed(range(n)):
        h = sol.dt[k]
        if sol.kind == 'heun':
            g2, _ = vjp_vel(net, xs[k] + h * vs[k], sol.t[k].expand(b) + h, y, 0.5 * h * lam)
            g1, _ = vjp_vel(net, xs[k], sol.t[k], y, 0.5 * h * lam + h * g2)
            lam = lam + g2 + g1
        else:
            w = weights(sol.C, k)
            ghd[:, :, k] = fdot(lam, sum(w[j] * vs[j] for j in range(k + 1)))
            for q, (i, j) in enumerate(sol.idx):
                if i == k:
                    gC[:, :, q] = h * fdot(lam, vs[j] - vs[k])
            for j in range(k + 1):
                mu[j] = mu[j] + h * w[j] * lam
            gx, gtk = vjp_vel(net, xs[k], sol.t[k], y, mu[k])
            lam = lam + gx
            gt[:, :, k] = gtk
            for lag in (1, 2):
                if k - lag >= 0:
                    cache[k, :, :, lag - 1] = fnorm(mu[k - lag])
        lams[k] = lam
    gh = ghd + torch.stack([gt[:, :, m + 1:].sum(-1) for m in range(n)], -1)
    return dict(lam=torch.stack(lams), mu=torch.stack(mu), cache=cache, gt=gt, ghd=ghd, gh=gh, gC=gC)


def autograd_ref(sol, net, x0, y, cost):
    """Full-graph reverse mode (exact): dJ/dx_k via retain_grad, dJ/dv_k, per-sample dJ/dh and dJ/dC through per-sample copies of the controls; cost(x_N) -> per-sample J [b]."""
    b = len(x0)
    with torch.enable_grad():
        h = sol.dt[None].repeat(b, 1).requires_grad_(True)
        C = sol.C[None].repeat(b, 1, 1).requires_grad_(True)
        t = torch.cat([torch.zeros(b, 1, device=DEV), torch.cumsum(h, 1)[:, :-1]], 1)
        x = x0.clone().requires_grad_(True)
        xs, vs = [x], []
        for i in range(sol.n):
            hb = h[:, i].view(-1, 1, 1, 1)
            v = vel(net, x, t[:, i], y)
            v.retain_grad()
            vs.append(v)
            if sol.kind == 'heun':
                x = x + 0.5 * hb * (v + vel(net, x + hb * v, t[:, i] + h[:, i], y))
            else:
                wts = torch.cat([C[:, i, :i], 1.0 - C[:, i, :i].sum(1, keepdim=True)], 1)
                x = x + hb * sum(wts[:, j].view(-1, 1, 1, 1) * vs[j] for j in range(i + 1))
            x.retain_grad()
            xs.append(x)
        cost(x).sum().backward()
    return [q.grad for q in xs], [q.grad for q in vs], h.grad, C.grad


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp(min=1e-30))


def unit_dirs(shape, seed):
    d = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(DEV)
    return d / fnorm(d).view(-1, 1, 1, 1)


def verify_solver(sol, net, x0, y, ref):
    """Manual adjoint vs autograd (all k, mu, h, C) and vs central FD in random unit directions at k = 0 and N//2, for an MSE cost and a fixed linear cost <r, x_N>."""
    rv = unit_dirs(x0.shape, 7) * 64.0
    costs = dict(mse=lambda x: (x - ref).pow(2).flatten(1).mean(1), lin=lambda x: (rv * x).flatten(1).sum(1))
    xs, vs = forward(sol, net, x0, y)
    L = torch.stack([2.0 * (xs[-1] - ref) / DIM, rv])
    res = backward(sol, net, xs, vs, y, L)
    out = dict(n=sol.n, kind=sol.kind)
    for c, (cn, fn) in enumerate(costs.items()):
        gx, gv, gh, gC = autograd_ref(sol, net, x0, y, fn)
        r = dict(lam_rel_per_k=[rel(res['lam'][k, c], gx[k]) for k in range(sol.n + 1)])
        r['lam_rel_max'] = max(r['lam_rel_per_k'])
        if sol.kind == 'ms':
            r['mu_rel_max'] = max(rel(res['mu'][j, c], gv[j]) for j in range(sol.n))
            r['gh_rel'] = rel(res['gh'][c], gh)
            r['gC_rel'] = rel(res['gC'][c], torch.stack([gC[:, i, j] for i, j in sol.idx], 1))
        fd = {}
        for k in sorted({0, sol.n // 2}):
            d = unit_dirs(x0.shape, 100 + k)
            an = float(fdot(res['lam'][k, c], d).double().sum())
            for eps in (1.0, 0.1, 0.01):
                jp = float(fn(forward_from(sol, net, k, xs[k] + eps * d, vs, y)).double().sum())
                jm = float(fn(forward_from(sol, net, k, xs[k] - eps * d, vs, y)).double().sum())
                fdv = (jp - jm) / (2 * eps)
                fd[f'k{k}_eps{eps:g}'] = dict(an=an, fd=fdv, rel=abs(fdv - an) / max(abs(an), 1e-30))
        r['fd'] = fd
        out[cn] = r
    return out


def load_data(m):
    x0, y, ref = sens_b.load_split('sit', 'test', m)
    return x0.reshape(-1, *LAT).float(), y, ref.reshape(-1, *LAT).float()


def mmd_cov(vae, dino, bank, z, chunk=8):
    """lam_N^(i) = M dMMD^2/dx_N^(i) (batch-coupled; features recomputed with grad per chunk so the chain rule is exact)."""
    M = len(z)
    f = dist_common.feats_nograd(vae, dino, z).detach().requires_grad_(True)
    with torch.enable_grad():
        val = dist_common.mmd2(f, bank)
        gf = torch.autograd.grad(val, f)[0]
    lam = torch.zeros_like(z)
    for b in range(0, M, chunk):
        with torch.enable_grad():
            zz = z[b:b + chunk].detach().clone().requires_grad_(True)
            lam[b:b + chunk] = M * torch.autograd.grad((dist_common.feats_grad(vae, dino, zz) * gf[b:b + chunk]).sum(), zz)[0]
    return lam, float(val)


def run_cov(net, m, raw, chunk):
    raw.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    x0, y, ref = load_data(m)
    ends, mse = {}, {}
    for name in solver_names():
        sol = Solver(name)
        ends[name] = torch.cat([forward(sol, net, x0[b:b + chunk].to(DEV), y[b:b + chunk].to(DEV))[0][-1] for b in range(0, m, chunk)])
        mse[name] = (ends[name] - ref.to(DEV)).pow(2).flatten(1).mean(1).cpu()
        print('cov fwd', name, 'mse', float(mse[name].mean()), f'{time.time() - t0:.0f}s', flush=True)
    vae, dino = sit_common.load_vae(), dist_common.load_dino()
    bank = dist_common.bank_feats(dino)
    own, mmd = {}, {}
    for name in solver_names():
        lm, mmd[name] = mmd_cov(vae, dino, bank, ends[name])
        own[name] = dict(own_mse=(2.0 * (ends[name] - ref.to(DEV)) / DIM).cpu(), own_mmd=lm.cpu())
        print('cov mmd', name, mmd[name], f'{time.time() - t0:.0f}s', flush=True)
    rand = torch.randn(m, *LAT, generator=torch.Generator().manual_seed(0))
    shared = dict(ref_mse=own['ref']['own_mse'], ref_mmd=own['ref']['own_mmd'], rand=rand, eul3_mse=own['euler_N3']['own_mse'])
    torch.save(dict(m=m, own=own, shared=shared, mse=mse, mmd=mmd, s=time.time() - t0), raw / 'cov.pt')


def covectors(cov, name):
    alias = dict(ref=dict(own_mse='ref_mse', own_mmd='ref_mmd'), euler_N3=dict(own_mse='eul3_mse')).get(name, {})
    cn = [c for c in OWN if c not in alias] + list(SHARED)
    return cn, alias, torch.stack([cov['own'][name][c] if c in OWN else cov['shared'][c] for c in cn])


def run_bwd(net, names, lo, hi, raw, chunk):
    cov = torch.load(raw / 'cov.pt')
    x0, y, _ = load_data(cov['m'])
    for name in names:
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        sol = Solver(name)
        cn, alias, Lall = covectors(cov, name)
        acc = {k: [] for k in ('U', 'nrm', 'gh', 'gt', 'ghd', 'gC', 'cache')}
        for b in range(lo, hi, chunk):
            e = min(b + chunk, hi)
            xs, vs = forward(sol, net, x0[b:e].to(DEV), y[b:e].to(DEV))
            r = backward(sol, net, xs, vs, y[b:e].to(DEV), Lall[:, b:e].to(DEV))
            lam = r['lam'].flatten(-3).permute(1, 2, 0, 3)
            nrm = lam.norm(dim=-1)
            acc['U'].append((lam / nrm[..., None].clamp(min=1e-38)).half().cpu())
            acc['nrm'].append(nrm.cpu())
            acc['cache'].append(r['cache'].permute(1, 2, 0, 3).cpu())
            for k in ('gh', 'gt', 'ghd', 'gC'):
                acc[k].append(r[k].cpu())
            print('bwd', name, f'{e}/{hi}', f'{time.time() - t0:.0f}s', f'peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GB', flush=True)
        out = {k: torch.cat(v, 1) for k, v in acc.items()}
        out.update(name=name, cn=cn, alias=alias, t=torch.cat([sol.t, torch.ones(1, device=DEV)]).cpu(), dt=sol.dt.cpu(), idx=sol.idx, lo=lo, hi=hi, s=time.time() - t0)
        torch.save(out, raw / f'bwd_{name}_{lo}.pt')


def run_check(net, a):
    x0, y, ref = load_data(4)
    x0, y, ref = x0.to(DEV), y.to(DEV), ref.to(DEV)
    out = dict(tf32=False, sdpa='MATH', batch=4)
    with torch.no_grad():
        tt = torch.tensor(0.37, device=DEV)
        out['vel_maxdiff_vs_sit_common'] = float((vel(net, x0, tt.expand(4), y) - sit_common.velocity(net, x0, tt, y)).abs().max())
        for name in ('mse_N5', 'mmd_N3'):
            _, _, ctls, _ = sens_b.load_controls('sit', f'g1375c4_s_{fam(name)}_N{nof(name)}')
            prob = sens_b.Problem('sit', net, nof(name), ctls['trained'])
            out[f'rollout_maxdiff_vs_sens_b_{name}'] = float((forward(Solver(name), net, x0, y)[0][-1] - prob.rollout(prob.p0(), x0, y)).abs().max())
    for name in ('euler_N3', 'mse_N5', 'mmd_N3', 'heun8'):
        t0 = time.time()
        out[name] = verify_solver(Solver(name), net, x0, y, ref)
        print('verify', name, json.dumps({c: {k: v for k, v in r.items() if k in ('lam_rel_max', 'mu_rel_max', 'gh_rel', 'gC_rel')} for c, r in out[name].items() if isinstance(r, dict)}),
              {c: {k: round(v['rel'], 6) for k, v in r['fd'].items()} for c, r in out[name].items() if isinstance(r, dict)}, f'{time.time() - t0:.0f}s', flush=True)
    Z.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Z / 'verify.json', 'w'), indent=1)
    raw = Path(a.raw)
    t0 = time.time()
    run_cov(net, a.m, raw, a.chunk)
    print('check-pipeline cov', f'{time.time() - t0:.0f}s', flush=True)
    t0 = time.time()
    run_bwd(net, solver_names(), 0, a.m, raw, a.chunk)
    print('check-pipeline bwd', f'{time.time() - t0:.0f}s', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', default='check')
    p.add_argument('--m', type=int, default=128)
    p.add_argument('--lo', type=int, default=0)
    p.add_argument('--hi', type=int, default=-1)
    p.add_argument('--solvers', default='all')
    p.add_argument('--chunk', type=int, default=16)
    p.add_argument('--raw', default=str(Z / 'raw'))
    p.add_argument('--figs', default=str(Z / 'figs'))
    a = p.parse_args()
    if a.mode == 'analyze':
        import costate_analyze
        costate_analyze.analyze(Path(a.raw), Path(a.figs))
        return
    sens_b.set_tf32(False)
    net = sens_b.load_model('sit')
    with sdpa_kernel(SDPBackend.MATH):
        if a.mode == 'check':
            run_check(net, a)
        elif a.mode == 'cov':
            run_cov(net, a.m, Path(a.raw), a.chunk)
        else:
            names = solver_names() if a.solvers == 'all' else a.solvers.split(',')
            run_bwd(net, names, a.lo, a.m if a.hi < 0 else a.hi, Path(a.raw), a.chunk)


if __name__ == '__main__':
    main()
