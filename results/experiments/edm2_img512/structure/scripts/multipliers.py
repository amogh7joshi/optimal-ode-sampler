"""KKT multipliers and relaxed reduced gradients of the A4all consistency constraints (c1 ODE row sums, c2 a_N, c3 tau = a) vs the drop-one ablations.
CLI: run --n --seed | aggregate | submit."""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import structure as st  # noqa: E402

oc, de, ST, X, DEV, SMAX = st.oc, st.de, st.ST, st.X, st.DEV, st.SMAX
OUT = ST / 'multipliers'
GROUPS = {1: 'A4no1', 2: 'A4no2', 3: 'A4no3'}
EPS = (1e-3, 1e-2, 1e-1)
PYS = 'edm2_img512/structure/scripts/multipliers.py'


def live_mask(n):
    return torch.tril(torch.ones(n + 1, n), -1)


def constraint_matrix(n):
    """Rows c1_1..c1_N, c2, c3_0..c3_{N-1}; columns a_1..a_N, live B_kj (row-major), tau_0..tau_{N-1}."""
    live = [tuple(i) for i in live_mask(n).nonzero().tolist()]
    pos = {kj: n + i for i, kj in enumerate(live)}
    p = n + len(live) + n
    A = np.zeros((2 * n + 1, p))
    for k in range(1, n + 1):
        for j in range(k):
            A[k - 1, pos[(k, j)]] = 1.0
        A[k - 1, k - 1] = 1.0 / SMAX
    A[n, n - 1] = 1.0
    for k in range(n):
        A[n + 1 + k, n + len(live) + k] = 1.0
        if k >= 1:
            A[n + 1 + k, k - 1] = -1.0
    return A, live


class Full:
    """Raw coordinates theta = (a_1..a_N, live B incl. row N, tau_0..tau_{N-1}) of one tableau."""

    def __init__(self, a, B, tau):
        n = len(tau)
        self.n = n
        t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device=DEV)
        self.al, self.Bl, self.tl = t(a[1:]).requires_grad_(True), t(B).requires_grad_(True), t(tau).requires_grad_(True)
        self.mask = live_mask(n).to(DEV)

    def rollout(self, ctx, noise, labels, grad=False):
        a = torch.cat([torch.full((1,), SMAX, device=DEV), self.al])
        return st.tab_rollout(ctx['net'], ctx['gnet'], ctx['w'], noise, labels, a, self.Bl * self.mask, self.tl, grad)

    def flat_grad(self):
        n = self.n
        gb = (self.Bl.grad * self.mask)[self.mask.bool()]
        return torch.cat([self.al.grad, gb, self.tl.grad]).double().cpu().numpy()


def exact_grad(ctx, F, split, bank, chunk=16, bs=64):
    """Exact dJ/dtheta over a set: features without grad, dMMD2/dfeats on the feature leaf, then per-chunk re-rollout with backward."""
    noise, labels = split[0], split[1]
    for q in (F.al, F.Bl, F.tl):
        q.grad = None
    with torch.no_grad():
        feats = torch.cat([ctx['feat'](F.rollout(ctx, noise[i:i + bs], labels[i:i + bs])) for i in range(0, len(noise), bs)])
    leaf = feats.detach().float().requires_grad_(True)
    J = oc.mmd2(leaf, bank)
    G, = torch.autograd.grad(J, leaf)
    for i in range(0, len(noise), chunk):
        f = ctx['feat'](F.rollout(ctx, noise[i:i + chunk], labels[i:i + chunk], grad=True), grad=True, chunk=2)
        (f * G[i:i + chunk]).sum().backward()
    return float(J), F.flat_grad()


def cos(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def kkt(g, A):
    lam = np.linalg.lstsq(A.T, -g, rcond=None)[0]
    res = float(np.linalg.norm(g + A.T @ lam) / np.linalg.norm(g))
    n = (A.shape[0] - 1) // 2
    return dict(lam_c1=lam[:n].tolist(), lam_c2=float(lam[n]), lam_c3=lam[n + 1:].tolist(), norm_c1=float(np.linalg.norm(lam[:n])), norm_c2=abs(float(lam[n])),
                norm_c3=float(np.linalg.norm(lam[n + 1:])), residual=res)


def relaxed_grads(a, B, tau, g, n, live):
    """Chain g (full coordinates) into the optimiser coordinates of each A4no_i; return the freed-direction part per group."""
    gb = np.zeros((n + 1, n))
    for i, (k, j) in enumerate(live):
        gb[k, j] = g[n + i]
    ga, gt = g[:n], g[n + len(live):]
    out = {}
    for c, arm in GROUPS.items():
        T = st.Tableau(a, B, tau, st.CONS[arm], torch.float64)
        av, Bv, tv = T.build(torch.float64)
        t = lambda v: torch.tensor(v, dtype=torch.float64, device=DEV)
        gr = torch.autograd.grad([av[1:], Bv, tv], T.params, grad_outputs=[t(ga), t(gb), t(gt)], allow_unused=True)
        gr = [torch.zeros_like(p) if q is None else q for p, q in zip(T.params, gr)]
        freed = [torch.zeros_like(q) for q in gr]
        if c == 1:
            freed[1] = gr[1] * T.sub
        elif c == 2:
            freed[0][-1] = gr[0][-1]
        else:
            freed[2] = gr[2]
        out[c] = dict(arm=arm, grads=[q.float() for q in gr], freed=[q.float() for q in freed], norm_freed=float(torch.sqrt(sum((q ** 2).sum() for q in freed))),
                      norm_full=float(torch.sqrt(sum((q ** 2).sum() for q in gr))))
    return out


@torch.no_grad()
def val_J(ctx, T, split, bank, bs=64):
    z = torch.cat([T.rollout(ctx, split[0][i:i + bs], split[1][i:i + bs]) for i in range(0, len(split[0]), bs)])
    return float(oc.mmd2(ctx['feat'](z), bank))


def fd_check(ctx, a, B, tau, rg, val, bank):
    res = {}
    for c, r in rg.items():
        if r['norm_freed'] == 0:
            continue
        T = st.Tableau(a, B, tau, st.CONS[r['arm']])
        base = val_J(ctx, T, val, bank)
        rows = []
        for eps in EPS:
            with torch.no_grad():
                for p, d in zip(T.params, r['freed']):
                    p.sub_(eps * d / r['norm_freed'])
            J = val_J(ctx, T, val, bank)
            with torch.no_grad():
                for p, d in zip(T.params, r['freed']):
                    p.add_(eps * d / r['norm_freed'])
            rows.append(dict(eps=eps, measured_dJ=J - base, predicted_dJ=-eps * r['norm_freed']))
        res[c] = dict(J_base=base, steps=rows)
    return res


def run(n, seed):
    torch.manual_seed(seed)
    ctx = oc.load_ctx(DEV)
    bank = torch.load(oc.REFS / 'bank.pt')['feats'].to(DEV)
    val, cal = (de.load_split(ctx, str(oc.REFS), s) for s in ('val', 'calib'))
    c = json.load(open(ST / 'controls' / f'st_A4all_N{n}_s{seed}.json'))
    a, B, tau = (np.array(c[k]) for k in ('a', 'B', 'tau'))
    A, live = constraint_matrix(n)
    half = len(cal[0]) // 2
    sets = dict(val=val, calib=cal, calib_h1=tuple(x[:half] for x in cal), calib_h2=tuple(x[half:] for x in cal))
    G, Js = {}, {}
    for name, s in sets.items():
        Js[name], G[name] = exact_grad(ctx, Full(a, B, tau), s, bank)
        print(f'N{n} s{seed} {name} J={Js[name]:.6g} |g|={np.linalg.norm(G[name]):.4g}', flush=True)
    res = dict(n=n, seed=seed, val_best=c['val_best'], J=Js, grad_norm={k: float(np.linalg.norm(v)) for k, v in G.items()}, n_theta=len(G['val']),
               cos_val_calib=cos(G['val'], G['calib']), cos_calib_halves=cos(G['calib_h1'], G['calib_h2']),
               split_half_se_rel=float(np.linalg.norm(G['calib_h1'] - G['calib_h2']) / 2 / np.linalg.norm(G['calib'])),
               c1_residual=float(np.abs(np.array(B).sum(1)[1:] - (1 - a[1:] / SMAX)).max()), c2_residual=float(abs(a[-1] - 0.002)), c3_residual=float(np.abs(tau - a[:n]).max()))
    for gname in ('val', 'calib'):
        rg = relaxed_grads(a, B, tau, G[gname], n, live)
        res[f'kkt_{gname}'] = kkt(G[gname], A)
        res[f'shadow_{gname}'] = {str(k): dict(arm=r['arm'], norm_freed=r['norm_freed'], norm_full=r['norm_full'], freed_over_J=r['norm_freed'] / Js[gname], full_over_J=r['norm_full'] / Js[gname])
                                  for k, r in rg.items()}
        if gname == 'val':
            res['fd_val'] = {str(k): v for k, v in fd_check(ctx, a, B, tau, rg, val, bank).items()}
    OUT.mkdir(exist_ok=True)
    json.dump(res, open(OUT / f'N{n}_s{seed}.json', 'w'), indent=1)
    print(json.dumps(res), flush=True)


def ms(v, sc=1.0, f='.3g'):
    v = np.asarray(v, dtype=float) * sc
    return f'{v.mean():{f}} +- {v.std():{f}}'


def kendall(x, y):
    s = [np.sign(x[i] - x[j]) * np.sign(y[i] - y[j]) for i in range(3) for j in range(i + 1, 3)]
    return float(np.mean(s))


def aggregate():
    abl = json.load(open(ST / 'results.json'))
    out, md = {}, ['\n## Multipliers vs ablations (auto, multipliers.py aggregate)',
                   'Definitions. theta = (a_1..a_N, every live B_kj incl. row N, tau_0..tau_{N-1}); g = dJ/dtheta exact (feature pass without grad, dMMD2/dfeats, per-chunk re-rollout backward), J = MMD2(phi(rollout), bank), at the A4all control.',
                   'Multipliers: lambda = argmin ||g + A^T lambda|| over rows c1_k = sum_j B_kj - (1 - a_k/80), c2 = a_N - 0.002, c3_k = tau_k - a_k; group value = ||lambda_i||; residual = ||g + A^T lambda|| / ||g||.',
                   'Shadow price of group i: norm of the gradient of J in the optimiser coordinates of A4no_i (log a, log tau, B) restricted to the coordinates freed by dropping c_i (c1: B_{k,k-1}; c2: log a_N; c3: log tau), at the A4all point; shown also divided by J (val).',
                   'FD check: step of length eps along minus the freed relaxed gradient in A4no_i coordinates, J recomputed on val; ratio = measured dJ / predicted (-eps x norm).',
                   'Ablation columns: A4no_i minus A4all, val MMD2 (x1e-5) and FID-50k, same seed. Entries are mean +- sd over seeds 123/124/125. Gradients from val (256) unless marked calib (1000).']
    for n in (4, 6):
        R = [json.load(open(OUT / f'N{n}_s{s}.json')) for s in st.SEEDS if (OUT / f'N{n}_s{s}.json').exists()]
        if not R:
            continue
        ab = {arm: {q['seed']: q for q in abl[f'{arm}_N{n}']['seeds']} for arm in ['A4all'] + list(GROUPS.values())}
        md += [f'\n### N = {n} (seeds {[r["seed"] for r in R]})',
               f'g quality: cos(g_val, g_calib) = {ms([r["cos_val_calib"] for r in R])}; cos(calib halves) = {ms([r["cos_calib_halves"] for r in R])}; split-half SE / |g_calib| = {ms([r["split_half_se_rel"] for r in R])}; '
               f'|g| val = {ms([r["grad_norm"]["val"] for r in R])}; control constraint residuals c1/c2/c3 max = {max(r["c1_residual"] for r in R):.2g} / {max(r["c2_residual"] for r in R):.2g} / {max(r["c3_residual"] for r in R):.2g}',
               f'KKT stationarity residual (val) = {ms([r["kkt_val"]["residual"] for r in R])}; (calib) = {ms([r["kkt_calib"]["residual"] for r in R])}',
               '\n| group | ||lambda|| val | ||lambda|| calib | shadow price val | shadow/J val | shadow/J calib | FD ratio eps 1e-3 | 1e-2 | 1e-1 | d val MMD (x1e-5) | d FID |', '|---|---|---|---|---|---|---|---|---|---|---|']
        o = out[f'N{n}'] = {}
        for c, arm in GROUPS.items():
            dv = [(ab[arm][r['seed']]['val_best'] - ab['A4all'][r['seed']]['val_best']) for r in R]
            df = [(ab[arm][r['seed']]['fid'] - ab['A4all'][r['seed']]['fid']) for r in R if ab[arm][r['seed']].get('fid') is not None and ab['A4all'][r['seed']].get('fid') is not None]
            fd = [[r['fd_val'][str(c)]['steps'][i]['measured_dJ'] / r['fd_val'][str(c)]['steps'][i]['predicted_dJ'] for r in R] for i in range(3)]
            o[arm] = dict(lam_val=[r['kkt_val'][f'norm_c{c}'] for r in R], lam_calib=[r['kkt_calib'][f'norm_c{c}'] for r in R], shadow=[r['shadow_val'][str(c)]['norm_freed'] for r in R],
                          shadow_over_J=[r['shadow_val'][str(c)]['freed_over_J'] for r in R], shadow_over_J_calib=[r['shadow_calib'][str(c)]['freed_over_J'] for r in R], fd_ratio=fd, d_val=dv, d_fid=df)
            md.append(f"| c{c} ({arm}) | {ms(o[arm]['lam_val'])} | {ms(o[arm]['lam_calib'])} | {ms(o[arm]['shadow'])} | {ms(o[arm]['shadow_over_J'])} | {ms(o[arm]['shadow_over_J_calib'])} | "
                      f"{ms(fd[0])} | {ms(fd[1])} | {ms(fd[2])} | {ms(dv, 1e5, '.2f')} | {ms(df, 1, '.2f') if df else 'pending'} |")
        kt, top, kc = [], [], []
        for i, r in enumerate(R):
            sp = [r['shadow_val'][str(c)]['freed_over_J'] for c in GROUPS]
            spc = [r['shadow_calib'][str(c)]['freed_over_J'] for c in GROUPS]
            gain = [-o[arm]['d_val'][i] for arm in GROUPS.values()]
            kt.append(kendall(sp, gain))
            kc.append(kendall(spc, gain))
            top.append(int(np.argmax(sp) == np.argmax(gain)))
        o['ranking'] = dict(kendall_val=kt, kendall_calib=kc, top1_match=top)
        md.append(f'\nRanking agreement (shadow/J vs val MMD gain from dropping, per seed): Kendall tau val-g = {kt}, calib-g = {kc}; top-1 match = {top}')
    json.dump(out, open(OUT / 'results.json', 'w'), indent=1)
    rd = (ST / 'README.md').read_text().split('\n## Multipliers vs ablations')[0]
    (ST / 'README.md').write_text(rd.rstrip('\n') + '\n' + '\n'.join(md) + '\n')
    print('\n'.join(md), flush=True)


def submit():
    OUT.mkdir(exist_ok=True)
    ids = []
    for n in (4, 6):
        for s in st.SEEDS:
            ids.append(st.sbatch(f'mult_N{n}_s{s}', 40, f'{st.PY} {PYS} run --n {n} --seed {s}'))
    agg = st.sbatch('mult_aggregate', 15, f'{st.PY} {PYS} aggregate', 'afterok:' + ':'.join(ids), gpu=False)
    (OUT / 'jobs.txt').write_text('\n'.join(f'mult_N{n}_s{s}: {i}' for (n, s), i in zip([(n, s) for n in (4, 6) for s in st.SEEDS], ids)) + f'\naggregate: {agg}\n')
    print(ids, agg)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['run', 'aggregate', 'submit'])
    pa.add_argument('--n', type=int)
    pa.add_argument('--seed', type=int, default=123)
    a = pa.parse_args()
    {'run': lambda: run(a.n, a.seed), 'aggregate': aggregate, 'submit': submit}[a.cmd]()


if __name__ == '__main__':
    main()
