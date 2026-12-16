"""Section Q: shadow prices of fixed conventions at A4all controls (N4/N6 x 3 seeds) + endpoint-only transversality test (MMD, 1000 test noises)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pmp_measure as pm  # noqa: E402

oc, de, st = pm.oc, pm.de, pm.st
DEV = pm.DEV
CTRL = pm.X / 'structure' / 'controls'
SEEDS = (123, 124, 125)


def load_tab(name):
    p = json.load(open(CTRL / f'{name}.json'))
    return tuple(np.array(p[k], dtype=np.float64) for k in ('a', 'B', 'tau'))


def to_ours(a, B, tau):
    n = len(tau)
    r = a[1:] / a[:-1]
    W = np.stack([(B[k + 1] - r[k] * B[k]) / (1 - r[k]) for k in range(n)])
    assert np.abs(np.tril(W).sum(1) - 1).max() < 1e-6
    return np.log(a), np.tril(W), np.log(tau / a[:n])


def rollout_w(ctx, noise, labels, l, W, xi):
    """Ours-form rollout with the full blend matrix W (rows sum to one by construction of the control)."""
    sig = l.exp()
    x = noise * sig[0]
    xs, ds, dhs = [x], [], []
    for k in range(len(sig) - 1):
        ds.append(checkpoint(oc.guided, ctx['net'], ctx['gnet'], ctx['w'], x, sig[k] * xi[k].exp(), labels, use_reentrant=False))
        dh = sum(W[k, j] * ds[j] for j in range(k + 1))
        r = sig[k + 1] / sig[k]
        x = r * x + (1.0 - r) * dh
        xs.append(x)
        dhs.append(dh)
    return xs, ds, dhs


@torch.no_grad()
def tab_latents(ctx, noise, labels, tab, bs=32):
    t = [torch.tensor(v, dtype=torch.float32, device=DEV) for v in tab]
    return torch.cat([st.tab_rollout(ctx['net'], ctx['gnet'], ctx['w'], noise[i:i + bs], labels[i:i + bs], *t) for i in range(0, len(noise), bs)])


def mmd_of(ctx, z, bank):
    return float(oc.mmd2(ctx['feat'](z).double(), bank.double()))


def shadow(ctx, name, data, bs=16):
    noise, labels, ref, bank, ft = data
    a, B, tau = load_tab(name)
    l0, W0, xi0 = to_ours(a, B, tau)
    N = len(tau)
    l, W, xi = (torch.tensor(v, dtype=torch.float32, device=DEV).requires_grad_(True) for v in (l0, W0, xi0))
    z = pm.final_latents(ctx, noise, labels, l.detach(), torch.tril(W.detach(), -1), xi.detach(), bs)
    fs = ctx['feat'](z)
    f = fs.double().requires_grad_(True)
    j = oc.mmd2(f, bank.double())
    g = torch.autograd.grad(j, f)[0].float()
    vec = pm.feat_vjp(ctx, z, g)
    sc = pm.RMS / max(float(vec.pow(2).mean().sqrt()), 1e-30)
    r = (l0[1:] - l0[:-1])
    r = np.exp(r)
    H, E, lam0x, dl, dW, form = np.zeros(N), np.zeros(N), 0.0, np.zeros(N + 1), np.zeros((N, N)), np.zeros(N)
    for i0 in range(0, len(noise), bs):
        sl = slice(i0, i0 + bs)
        xs, ds, dhs = rollout_w(ctx, noise[sl], labels[sl], l, W, xi)
        gr = torch.autograd.grad(xs[N], xs[:N] + [l, W, xi], grad_outputs=vec[sl] * sc, retain_graph=True)
        gr = [v.double() / sc for v in gr]
        lam = [v.float() for v in gr[:N]] + [vec[sl]]
        dl += gr[N].cpu().numpy()
        dW += gr[N + 1].cpu().numpy()
        E += gr[N + 2].cpu().numpy()
        lam0x += float((lam[0].double() * xs[0].detach().double()).sum())
        for k in range(N):
            H[k] += float((lam[k + 1].double() * (xs[k + 1] - dhs[k]).detach().double()).sum())
            form[k] += (1 - r[k]) * float((lam[k + 1].double() * ds[k].detach().double()).sum())
        print(f'{name} chunk {i0 + bs}', flush=True)
    id0 = lam0x - H[0] + E[0]
    idk = [H[k - 1] - H[k] + E[k] for k in range(1, N)]
    interior = np.abs(dl[1:N])
    med = float(np.median(interior))
    nu = np.diag(dW).copy()
    stat = []
    for k in range(N):
        live = [q for q in range(k + 1) if abs(W0[k, q]) > 1e-9]
        stat.append(float(max(abs(dW[k, q] - nu[k]) for q in live) / max(abs(nu[k]), 1e-30)))
    gaps = (a[1:] / a[:-1]).tolist()
    return dict(control=name, N=N, J=float(j.detach()), med_interior=med, H_Nm1=float(H[N - 1]), dJdlN_auto=float(dl[N]), dJdl0_auto=float(dl[0]), dJdl0_identity=float(id0),
                dJdl0_relerr=abs(dl[0] - id0) / max(abs(dl[0]), 1e-30), dJdl_interior=dl[1:N].tolist(), dJdl_interior_identity=idk, nu=nu.tolist(), nu_formula=form.tolist(),
                nu_relerr=float(np.abs(nu - form).max() / max(np.abs(form).max(), 1e-30)), stationarity_resid=stat, gaps=gaps, max_gap=max(gaps), a=a.tolist(),
                ratios=dict(H_Nm1=float(H[N - 1]) / med, dJdl0=float(dl[0]) / med, nu=(nu / med).tolist()))


def endpoint(ctx, name, base, data):
    noise, labels, ref, bank, ft = data
    a, B, tau = load_tab(name)
    n, seed = base['N'], int(name.split('_s')[1])
    rows = []
    for s2 in SEEDS:
        a2 = a.copy()
        a2[-1] = load_tab(f'st_A4no2_N{n}_s{s2}')[0][-1]
        jv = mmd_of(ctx, tab_latents(ctx, noise, labels, (a2, B, tau)), bank)
        rows.append(dict(aN_from_seed=s2, aN=float(a2[-1]), J=jv, dJ_actual=jv - base['J_tab'], dJ_pred=base['H_Nm1'] * float(np.log(a2[-1] / 0.002))))
    ref_tab = load_tab(f'st_A4no2_N{n}_s{seed}')
    return rows, mmd_of(ctx, tab_latents(ctx, noise, labels, ref_tab), bank)


def fmt(v):
    return f'{v:.3e}'


def write_md(res, path):
    L = ['# Shadow prices at A4all controls (MMD on 1000 test noises, fp16 nets, ours-form rollout of the tableau)', '', 'Normaliser: median_k |dJ/dl_k| over interior nodes k=1..N-1.', '',
         '## Shadow prices', '', '| control | J | med interior | H_{N-1} | H/med | dJ/dl_0 | dJ/dl_0 / med | l0 identity relerr | blend nu_k / med | nu relerr (autograd vs formula) | stationarity resid per row | max a_{k+1}/a_k |', '|' + '---|' * 12]
    for r in res:
        L.append(f"| {r['control']} | {fmt(r['J'])} | {fmt(r['med_interior'])} | {fmt(r['H_Nm1'])} | {r['ratios']['H_Nm1']:+.2f} | {fmt(r['dJdl0_auto'])} | {r['ratios']['dJdl0']:+.2f} | {fmt(r['dJdl0_relerr'])} | "
                 f"{', '.join(f'{v:+.2f}' for v in r['ratios']['nu'])} | {fmt(r['nu_relerr'])} | {', '.join(f'{v:.2e}' for v in r['stationarity_resid'])} | {r['max_gap']:.3f} |")
    L += ['', 'Sign convention: dJ/dl_0 > 0 means a free sigma_max would be predicted to decrease. Ordering inactive when max gap ratio < 1.', '', '## Endpoint-only test (replace only a_N; B, tau, a_0..a_{N-1} fixed; tableau rollout)', '',
          '| control | a_N from seed | a_N | J(A4all) | J(endpoint-only) | actual dJ | predicted H_{N-1} log(a_N/0.002) | J(A4no2 own seed) |', '|' + '---|' * 8]
    for r in res:
        for e in r.get('endpoint', []):
            L.append(f"| {r['control']} | {e['aN_from_seed']} | {e['aN']:.4f} | {fmt(r['J_tab'])} | {fmt(e['J'])} | {fmt(e['dJ_actual'])} | {fmt(e['dJ_pred'])} | {fmt(r['J_A4no2'])} |")
    path.write_text('\n'.join(L) + '\n')


def main():
    ctx = oc.load_ctx(DEV)
    noise, labels, ref = de.load_split(ctx, str(oc.REFS), 'test')
    noise, labels, ref = noise[:1000], labels[:1000], ref[:1000]
    bank = torch.load(oc.REFS / 'bank.pt')['feats'].to(DEV)
    data = (noise, labels, ref, bank, ctx['feat'](ref))
    res = []
    t0 = time.time()
    for n in (4, 6):
        for s in SEEDS:
            name = f'st_A4all_N{n}_s{s}'
            r = shadow(ctx, name, data)
            r['J_tab'] = mmd_of(ctx, tab_latents(ctx, noise, labels, load_tab(name)), bank)
            res.append(r)
            json.dump(res, open(HERE.parent / 'shadow_prices.json', 'w'))
            print(name, 'done', time.time() - t0, flush=True)
    write_md(res, HERE.parent / 'shadow_prices.md')
    for r in res:
        r['endpoint'], r['J_A4no2'] = endpoint(ctx, r['control'], r, data)
        json.dump(res, open(HERE.parent / 'shadow_prices.json', 'w'))
        write_md(res, HERE.parent / 'shadow_prices.md')
        print(r['control'], 'endpoint done', time.time() - t0, flush=True)


if __name__ == '__main__':
    main()
