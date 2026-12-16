"""PMP / costate measurement bundle P1-P4 for EDM2-S img512 controls (no training).
Rollout in ours form (grid l_k = log sigma_k, history blend C, evaluation shift xi); costates by autograd with the two-pass exact trick.
P1: H_k, E_k, dJ/dl_k identity.  P2: dual-weighted hold error.  P3: discrete vs ODE adjoint.  P4: MMD anatomy.
CLI: run --control NAME | aggregate."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

X = Path(__file__).resolve().parents[2]
PMP = X / 'pmp'
sys.path.insert(0, str(X / 'scripts'))
sys.path.insert(0, str(X / 'structure' / 'scripts'))
import oc_edm2 as oc  # noqa: E402
import design_edm2 as de  # noqa: E402
import structure as st  # noqa: E402

DEV = 'cuda'
COSTS = ('mse', 'mmd', 'pdino')
RMS = 0.01


def load_control(name):
    """(l, C, xi, tableau_check_inputs) as float64 numpy; ours JSON, ddim_N<n>, or structure tableau st_*."""
    if name.startswith('ddim_N'):
        n = int(name[6:])
        return np.log(oc.rho_sigmas(n)), np.zeros((n, n)), np.zeros(n), None
    if name.startswith('st_'):
        p = json.load(open(X / 'structure' / 'controls' / f'{name}.json'))
        a, B, tau = (np.array(p[k], dtype=np.float64) for k in ('a', 'B', 'tau'))
        n = len(tau)
        r = a[1:] / a[:-1]
        W = np.stack([(B[k + 1] - r[k] * B[k]) / (1 - r[k]) for k in range(n)])
        C = np.tril(W, -1)
        assert np.abs(np.diag(W) - (1 - C.sum(1))).max() < 1e-6, 'W rows must sum to 1'
        return np.log(a), C, np.log(tau / a[:n]), (a, B, tau)
    p = json.load(open(oc.CONTROLS / f'{name}.json'))
    xi = np.array(p['xi']) if p.get('xi') is not None else np.zeros(p['n'])
    return np.log(np.array(p['sigmas'])), np.array(p['C']), xi, None


def get_prec(ctx):
    return (ctx['net'].use_fp16, torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)


def set_prec(ctx, state):
    for m in (ctx['net'], ctx['gnet']):
        m.use_fp16 = state[0]
    torch.backends.cuda.matmul.allow_tf32 = state[1]
    torch.backends.cudnn.allow_tf32 = state[2]


def rollout(ctx, noise, labels, l, C, xi, grad):
    """Generic ours-form rollout; returns x_0..x_N, D_0..D_{N-1}, Dhat_0..Dhat_{N-1} (graph kept when grad)."""
    sig = l.exp()
    x = noise * sig[0]
    xs, ds, dhs = [x], [], []
    for k in range(len(sig) - 1):
        s = sig[k] * xi[k].exp()
        ds.append(checkpoint(oc.guided, ctx['net'], ctx['gnet'], ctx['w'], x, s, labels, use_reentrant=False) if grad else oc.guided(ctx['net'], ctx['gnet'], ctx['w'], x, s, labels))
        wts = torch.cat([C[k, :k], (1.0 - C[k, :k].sum()).view(1)])
        dh = sum(wts[j] * ds[j] for j in range(k + 1))
        r = sig[k + 1] / sig[k]
        x = r * x + (1.0 - r) * dh
        xs.append(x)
        dhs.append(dh)
    return xs, ds, dhs


@torch.no_grad()
def final_latents(ctx, noise, labels, l, C, xi, bs):
    return torch.cat([rollout(ctx, noise[i:i + bs], labels[i:i + bs], l, C, xi, False)[0][-1] for i in range(0, len(noise), bs)])


def check_conversion(ctx, name, tab, noise, labels):
    """Relative L2 between structure.tab_rollout and the converted ours-form rollout (fp32, no TF32)."""
    prev = get_prec(ctx)
    set_prec(ctx, (False, False, False))
    l, C, xi, _ = load_control(name)
    t = [torch.tensor(v, dtype=torch.float64, device=DEV) for v in tab]
    with torch.no_grad():
        ref = st.tab_rollout(ctx['net'], ctx['gnet'], ctx['w'], noise, labels, *t)
        mine = rollout(ctx, noise, labels, *(torch.tensor(v, dtype=torch.float32, device=DEV) for v in (l, C, xi)), False)[0][-1]
    set_prec(ctx, prev)
    rel = float((mine - ref).norm() / ref.norm())
    assert rel < 1e-5, (name, rel)
    return rel


def kern(a, b):
    return (a @ b.T / a.shape[1] + 1) ** 3


def feat_vjp(ctx, z, g):
    """J_phi(z)^T g, chunked, through decode + DINO."""
    out = torch.zeros_like(z)
    for i in range(0, len(z), 8):
        zc = z[i:i + 8].detach().requires_grad_(True)
        ctx['feat'](zc, grad=True).backward(g[i:i + 8].float())
        out[i:i + 8] = zc.grad
    return out


def mmd_mid_grad(fs, ft, bank):
    """Gradient (per feature) of the mixture witness: 0.5 solver set (self excluded) + 0.5 teacher set vs bank, times 1/n."""
    f = fs.double().requires_grad_(True)
    n = len(f)
    ks = kern(f, fs.double())
    w = 2 * (0.5 * (ks.sum(1) - ks.diagonal()) / (n - 1) + 0.5 * kern(f, ft.double()).mean(1) - kern(f, bank.double()).mean(1))
    return torch.autograd.grad(w.mean(), f)[0].float()


def cosine(a, b):
    return float((a.flatten() * b.flatten()).sum() / (a.norm() * b.norm() + 1e-30))


def anatomy(fs, bank):
    """P4: moment split of J (U-statistics, float64), attraction/repulsion and moment-order split of dJ/dfeats."""
    f = fs.double().requires_grad_(True)
    b = bank.double()
    n, m, d = len(f), len(b), f.shape[1]
    saa, sbb, sab = f @ f.T / d, b @ b.T / d, f @ b.T / d
    terms = []
    for p, cf in ((1, 3.0), (2, 3.0), (3, 1.0)):
        terms.append(cf * (((saa ** p).sum() - (saa.diagonal() ** p).sum()) / (n * (n - 1)) + ((sbb ** p).sum() - (sbb.diagonal() ** p).sum()) / (m * (m - 1)) - 2 * (sab ** p).mean()))
    j = oc.mmd2(f, b)
    gm = [torch.autograd.grad(t, f, retain_graph=True)[0] for t in terms]
    kaa = (saa + 1) ** 3
    g_rep = torch.autograd.grad((kaa.sum() - kaa.diagonal().sum()) / (n * (n - 1)), f, retain_graph=True)[0]
    g_att = torch.autograd.grad(-2 * ((sab + 1) ** 3).mean(), f)[0]
    info = dict(J=float(j), moment_terms=[float(t) for t in terms], moment_sum=float(sum(terms)), moment_sum_resid=abs(float(sum(terms)) - float(j)) / max(abs(float(j)), 1e-30),
                gfeat_norm_rep=float(g_rep.norm()), gfeat_norm_att=float(g_att.norm()), gfeat_cos_rep_att=cosine(g_rep, g_att), gfeat_norm_total=float((g_rep + g_att).norm()),
                gfeat_norm_by_moment=[float(g.norm()) for g in gm])
    return info, g_rep.float(), g_att.float()


def snr_probe(ctx, z, fs, bank, probes=8, sets=16, mates=31):
    """P4: SNR of lambda_N for fixed probe samples over random sets of batch-mates."""
    gen = torch.Generator().manual_seed(0)
    out = []
    for i in range(probes):
        gs = []
        for _ in range(sets):
            others = torch.randperm(len(z) - 1, generator=gen)[:mates]
            others = others + (others >= i).long()
            f = fs[[i] + others.tolist()].detach().double().requires_grad_(True)
            gs.append(torch.autograd.grad(oc.mmd2(f, bank.double()), f)[0][0].float())
        zr = z[i:i + 1].repeat(sets, 1, 1, 1).detach().requires_grad_(True)
        ctx['feat'](zr, grad=True).backward(torch.stack(gs))
        lam = zr.grad.flatten(1)
        mean = lam.mean(0)
        out.append(dict(snr=float(mean.norm() / (lam - mean).pow(2).sum(1).mean().sqrt()), norm=float(mean.norm())))
    return out


def build_terminals(ctx, cost, z, ref, fs, ft, bank, p4):
    """Cost value, teacher cost, discrete terminal costate, midpoint terminal costate (and P4 extras for mmd)."""
    n = len(z)
    if cost == 'mse':
        d = z - ref
        return dict(J=float(d.pow(2).mean()), Jt=0.0, disc=2 * d / d.numel(), mid=d / d.numel())
    if cost == 'pdino':
        d = fs - ft
        return dict(J=float(d.pow(2).sum(1).mean()), Jt=0.0, disc=feat_vjp(ctx, z, 2 * d / n), mid=feat_vjp(ctx, z, d / n))
    f = fs.double().requires_grad_(True)
    j = oc.mmd2(f, bank.double())
    g = torch.autograd.grad(j, f)[0].float()
    out = dict(J=float(j.detach()), Jt=float(oc.mmd2(ft.double(), bank.double())), disc=feat_vjp(ctx, z, g), mid=feat_vjp(ctx, z, mmd_mid_grad(fs, ft, bank)))
    if p4:
        info, g_rep, g_att = anatomy(fs, bank)
        out.update(p4=info, rep=feat_vjp(ctx, z, g_rep), att=feat_vjp(ctx, z, g_att))
        if n >= 64:
            out['p4']['snr_probe'] = snr_probe(ctx, z, fs, bank)
    return out


def point(ctx, x, l, labels, lam, need):
    """D(x, exp(l)) and the VJPs J_D^T lam_r for each costate vector (only when need)."""
    s = torch.tensor(math.exp(l), device=x.device)
    if not need:
        with torch.no_grad():
            return oc.guided(ctx['net'], ctx['gnet'], ctx['w'], x, s, labels), None
    xg = x.detach().requires_grad_(True)
    d = oc.guided(ctx['net'], ctx['gnet'], ctx['w'], xg, s, labels)
    jt = [torch.autograd.grad(d, xg, grad_outputs=v, retain_graph=i < len(lam) - 1)[0] for i, v in enumerate(lam)]
    return d.detach(), jt


def sweep(ctx, xs, dhs, ls, labels, terms):
    """8-substep exponential-Euler adjoint of the exact ODE along the solver path; returns sum_i lam.e at 4 points per step, mean ||e||, lam_bar(l_k)."""
    n, R = len(dhs), len(terms)
    lam = [t.clone() for t in terms]
    cs, en = np.zeros((R, n, 9)), np.zeros((n, 4))
    lbar = [[None] * n for _ in range(R)]
    jt = None
    for k in range(n - 1, -1, -1):
        h = ls[k] - ls[k + 1]
        if k == n - 1:
            d_hi, jt = point(ctx, xs[n], ls[n], labels, lam, True)
        e = d_hi - dhs[k]
        for r in range(R):
            cs[r, k, 8] += float((lam[r] * e).sum())
        for m in range(7, -1, -1):
            ed = math.exp(-h / 8)
            lam = [ed * a + (1 - ed) * b for a, b in zip(lam, jt)]
            x = dhs[k] + (xs[k] - dhs[k]) * math.exp(-m * h / 8)
            d, jt = point(ctx, x, ls[k] - m * h / 8, labels, lam, m > 0 or k > 0)
            e = d - dhs[k]
            if m % 2 == 0:
                en[k, m // 2] += float(e.flatten(1).norm(dim=1).sum())
            for r in range(R):
                cs[r, k, m] += float((lam[r] * e).sum())
        d_hi = d
        for r in range(R):
            lbar[r][k] = lam[r]
    return cs, en, lbar


def run_control(ctx, name, args, data):
    noise, labels, ref, bank, ft = data
    n, bs = len(noise), args.bs
    l0, C0, xi0, tab = load_control(name)
    N = len(xi0)
    res_conv = None
    if tab is not None:
        res_conv = check_conversion(ctx, name, tab, noise[:16], labels[:16])
        print(f'{name} tableau conversion rel L2 = {res_conv:.3e}', flush=True)
    if args.fp32:
        set_prec(ctx, (False, False, False))
    l, C, xi = (torch.tensor(v, dtype=torch.float32, device=DEV).requires_grad_(True) for v in (l0, C0, xi0))
    t0 = time.time()
    z = final_latents(ctx, noise, labels, l.detach(), C.detach(), xi.detach(), bs)
    fs = ctx['feat'](z)
    t_a = time.time() - t0
    costs = args.costs.split(',')
    T = {c: build_terminals(ctx, c, z, ref, fs, ft, bank, c == 'mmd' and not args.fp32) for c in costs}
    t_t = time.time() - t0 - t_a
    keys = [(c, 'disc') for c in costs] + [(c, v) for c in costs for v in ('rep', 'att') if v in T[c]]
    vec = {k: T[k[0]][k[1]] for k in keys}
    sc = {k: RMS / max(float(v.pow(2).mean().sqrt()), 1e-30) for k, v in vec.items()}
    ls = l0.tolist()
    acc = {c: dict(H=np.zeros(N), dl=np.zeros(N + 1), dC=np.zeros((N, N)), form=np.zeros((N, N)), E=np.zeros(N), lam=np.zeros(N + 1)) for c in costs}
    ctrl = {k: np.zeros(N + 1 + N * N + N) for k in keys if k[1] in ('rep', 'att')}
    p2 = {c: dict(cs=np.zeros((N, 9)), en=np.zeros((N, 4))) for c in costs}
    p3 = {c: dict(rel=np.zeros(N), cos=np.zeros(N), cnt=0) for c in costs}
    sig_d = l.detach().exp()
    r_d = sig_d[1:] / sig_d[:-1]
    for i0 in range(0, n, bs):
        sl = slice(i0, i0 + bs)
        xs, ds, dhs = rollout(ctx, noise[sl], labels[sl], l, C, xi, True)
        lamk = {}
        for k in keys:
            ins = xs[:N] + [l, C, xi] if k[1] == 'disc' else [l, C, xi]
            g = torch.autograd.grad(xs[N], ins, grad_outputs=vec[k][sl] * sc[k], retain_graph=True, allow_unused=True)
            g = [None if v is None else v.double() / sc[k] for v in g]
            gl, gC, gx = g[-3:]
            if k[1] != 'disc':
                ctrl[k] += torch.cat([gl.flatten(), torch.tril(gC, -1).flatten(), gx.flatten()]).cpu().numpy()
                continue
            lam = [v.float() for v in g[:N]] + [vec[k][sl]]
            lamk[k[0]] = lam
            a = acc[k[0]]
            a['dl'] += gl.cpu().numpy()
            a['dC'] += gC.cpu().numpy()
            a['E'] += gx.cpu().numpy()
            for j in range(N):
                a['H'][j] += float((lam[j + 1].double() * (xs[j + 1] - dhs[j]).detach().double()).sum())
                a['lam'][j] += float(lam[j].double().pow(2).sum())
                for q in range(j):
                    a['form'][j, q] += (1 - r_d[j].double()) * float((lam[j + 1].double() * (ds[q] - ds[j]).detach().double()).sum())
            a['lam'][N] += float(lam[N].double().pow(2).sum())
        if args.stages == 'all':
            xd, dd = [v.detach() for v in xs], [v.detach() for v in dhs]
            terms = [T[c]['mid'][sl] for c in costs]
            do3 = i0 < args.n3
            if do3:
                terms += [T[c]['disc'][sl] for c in costs]
            scs = [RMS / max(float(v.pow(2).mean().sqrt()), 1e-30) for v in terms]
            cs, en, lbar = sweep(ctx, xd, dd, ls, labels[sl], [v * s for v, s in zip(terms, scs)])
            for ci, c in enumerate(costs):
                p2[c]['cs'] += cs[ci] / scs[ci]
            p2[costs[0]]['en'] += en
            if do3:
                for ci, c in enumerate(costs):
                    for k in range(N):
                        lb = (lbar[len(costs) + ci][k] / scs[len(costs) + ci]).flatten(1)
                        ld = lamk[c][k].detach().flatten(1)
                        p3[c]['rel'][k] += float(((lb - ld).norm(dim=1) / ld.norm(dim=1)).sum())
                        p3[c]['cos'][k] += float(torch.nn.functional.cosine_similarity(lb, ld, dim=1).sum())
                    p3[c]['cnt'] += len(ld)
        print(f'{name} chunk {i0 + bs}/{n} {time.time() - t0:.0f}s', flush=True)
    t_b = time.time() - t0 - t_a - t_t
    h = np.diff(-np.array(ls))
    out_dir = Path(args.out_dir)
    for c in costs:
        a = acc[c]
        resid = [abs(a['dl'][k] - (a['H'][k - 1] - a['H'][k] + a['E'][k])) / max(abs(a['dl'][k]), 1e-30) for k in range(1, N)]
        low = np.tril(np.ones((N, N)), -1) > 0
        res = dict(control=name, cost=c, N=N, n=n, fp32=bool(args.fp32), J=T[c]['J'], J_teacher=T[c]['Jt'], conv_rel=res_conv, l=ls, xi=xi0.tolist(), C=C0.tolist(),
                   timing=dict(rollout_s=t_a, terminals_s=t_t, chunks_s=t_b),
                   P1=dict(H=a['H'].tolist(), E=a['E'].tolist(), dJdl=a['dl'].tolist(), resid=resid, resid_max=max(resid) if resid else 0.0, H_last=a['H'][N - 1], dJdl_N=a['dl'][N],
                           resid_N=abs(a['dl'][N] - a['H'][N - 1]) / max(abs(a['dl'][N]), 1e-30), dJdC_auto=a['dC'].tolist(), dJdC_formula=a['form'].tolist(),
                           dJdC_relerr=float(np.linalg.norm((a['dC'] - a['form'])[low]) / max(np.linalg.norm(a['form'][low]), 1e-30)), lam_norm=np.sqrt(a['lam']).tolist()))
        if args.stages == 'all':
            cs9 = p2[c]['cs']
            trap = -float((h / 8 * (cs9[:, 0] / 2 + cs9[:, 1:8].sum(1) + cs9[:, 8] / 2)).sum())
            contrib = -cs9[:, 0:8:2] * (h / 4)[:, None]
            pred, actual = float(contrib.sum()), T[c]['J'] - T[c]['Jt']
            res['P2'] = dict(c_density=cs9[:, 0:8:2].tolist(), c_density_8sub=cs9.tolist(), pred_dJ_trapezoid=trap, contrib=contrib.tolist(), step_sum=contrib.sum(1).tolist(), pred_dJ=pred, actual_dJ=actual,
                             pred_over_actual=pred / actual if actual else None, K=float(np.abs(contrib).sum() / max(abs(pred), 1e-30)),
                             e_mean_norm=(p2[costs[0]]['en'] / n).tolist(), int_e=float((p2[costs[0]]['en'] / n * (h / 4)[:, None]).sum()))
            res['P3'] = dict(n=p3[c]['cnt'], rel=(p3[c]['rel'] / max(p3[c]['cnt'], 1)).tolist(), cos=(p3[c]['cos'] / max(p3[c]['cnt'], 1)).tolist())
        if c == 'mmd' and 'p4' in T[c]:
            g = {k[1]: ctrl[k] for k in ctrl if k[0] == 'mmd'}
            tot = np.concatenate([a['dl'], np.tril(a['dC'], -1).flatten(), a['E']])
            res['P4'] = dict(T[c]['p4'], ctrl_norm_rep=float(np.linalg.norm(g['rep'])), ctrl_norm_att=float(np.linalg.norm(g['att'])),
                             ctrl_cos_rep_att=float(g['rep'] @ g['att'] / (np.linalg.norm(g['rep']) * np.linalg.norm(g['att']) + 1e-30)), ctrl_norm_total=float(np.linalg.norm(tot)),
                             ctrl_sum_resid=float(np.linalg.norm(g['rep'] + g['att'] - tot) / max(np.linalg.norm(tot), 1e-30)))
        out_dir.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out_dir / f'{name}_{c}{"_fp32" if args.fp32 else ""}.json', 'w'))
        print(json.dumps({k: res[k] for k in ('control', 'cost', 'J', 'J_teacher', 'timing')} | {'resid_max': res['P1']['resid_max'], 'resid_N': res['P1']['resid_N'], 'dJdC_relerr': res['P1']['dJdC_relerr'],
                                                                                              'P2': {k: v for k, v in res.get('P2', {}).items() if k in ('pred_dJ', 'pred_dJ_trapezoid', 'actual_dJ', 'K', 'int_e')}}), flush=True)


def aggregate():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [json.load(open(f)) for f in sorted(PMP.glob('*_*.json')) if 'smoke' not in f.name]
    lines = ['# PMP / costate measurements (EDM2-S img512)', '', 'c_density = sum_i lam_bar.e; contribution = -c * h/4 (sums to predicted dJ = J(solver) - J(teacher)); K = sum|contrib| / |sum contrib|.', '']
    (PMP / 'figs').mkdir(exist_ok=True)
    for N in sorted({r['N'] for r in rows}):
        sub = [r for r in rows if r['N'] == N]
        lines += [f'## N = {N}', '', '| control | cost | fp32 | J | J teacher | pred dJ | actual dJ | pred/actual | K | int e | max resid | resid N | H_last | max abs E / max abs H | dJdC relerr | P3 min cos |', '|' + '---|' * 16]
        for r in sub:
            p1, p2, p3 = r['P1'], r.get('P2', {}), r.get('P3', {})
            ratio = max(abs(v) for v in p1['E']) / max(max(abs(v) for v in p1['H']), 1e-30)
            lines.append(f"| {r['control']} | {r['cost']} | {r['fp32']} | {r['J']:.3e} | {r['J_teacher']:.3e} | {p2.get('pred_dJ', float('nan')):.3e} | {p2.get('actual_dJ', float('nan')):.3e} | "
                         f"{p2.get('pred_over_actual') or float('nan'):.2f} | {p2.get('K', float('nan')):.2f} | {p2.get('int_e', float('nan')):.3e} | {p1['resid_max']:.2e} | {p1['resid_N']:.2e} | "
                         f"{p1['H_last']:.3e} | {ratio:.2e} | {p1['dJdC_relerr']:.2e} | {min(p3['cos']) if p3 else float('nan'):.3f} |")
        lines.append('')
        for fig_name, ylabel in (('H', 'Hamiltonian H_k (constant per step)'), ('c', 'contribution density -sum_i lam_bar.e per unit log sigma')):
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            for ax, c in zip(axes, COSTS):
                for r in [s for s in sub if s['cost'] == c and not s['fp32']]:
                    ls = r['l']
                    if fig_name == 'H':
                        ax.step(ls[:-1] + [ls[-1]], r['P1']['H'] + [r['P1']['H'][-1]], where='post', lw=1, label=r['control'])
                    elif 'P2' in r:
                        pts = [ls[k] - m * (ls[k] - ls[k + 1]) / 4 for k in range(N) for m in range(4)]
                        ax.plot(pts, [-v for row in r['P2']['c_density'] for v in row], marker='.', lw=1, label=r['control'])
                ax.set_xlabel('l = log sigma')
                ax.set_ylabel(ylabel)
                ax.set_title(f'N={N}, terminal cost {c}')
                ax.axhline(0, color='k', lw=0.5)
                ax.legend(fontsize=5)
            fig.tight_layout()
            fig.savefig(PMP / 'figs' / f'{fig_name}_{N}.png', dpi=130)
            plt.close(fig)
    (PMP / 'summary.md').write_text('\n'.join(lines))
    print('wrote summary.md', flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['run', 'aggregate'])
    pa.add_argument('--control')
    pa.add_argument('--n', type=int, default=1000)
    pa.add_argument('--n3', type=int, default=128)
    pa.add_argument('--bs', type=int, default=16)
    pa.add_argument('--costs', default='mse,mmd,pdino')
    pa.add_argument('--stages', default='all', choices=['all', 'p1'])
    pa.add_argument('--fp32', action='store_true')
    pa.add_argument('--out-dir', default=str(PMP))
    a = pa.parse_args()
    if a.cmd == 'aggregate':
        aggregate()
        return
    ctx = oc.load_ctx(DEV)
    noise, labels, ref = de.load_split(ctx, str(oc.REFS), 'test')
    noise, labels, ref = noise[:a.n], labels[:a.n], ref[:a.n]
    bank = torch.load(oc.REFS / 'bank.pt')['feats'].to(DEV)
    ft = ctx['feat'](ref)
    run_control(ctx, a.control, a, (noise, labels, ref, bank, ft))


if __name__ == '__main__':
    main()
