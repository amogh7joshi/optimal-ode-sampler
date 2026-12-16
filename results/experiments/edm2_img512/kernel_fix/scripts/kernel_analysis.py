"""K analysis for one N: moment-term anatomy (U-statistic ||dM_p||^2, p=1..6) of the current / unscaled cubic / RBF costs and control-gradient SNR over 16 minibatches of 32 calib noises."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

X = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(X / 'scripts'))
import oc_edm2 as oc  # noqa: E402
import design_edm2 as de  # noqa: E402
import tv_terms as tv  # noqa: E402

DEV = 'cuda'
KF = X / 'kernel_fix'
PMAX = 6
SEEDS = (123, 124)
TEST_N = 1000
NB, MB = 16, 32


def moment_u(a, b, p):
    """Unbiased ||M_p(a) - M_p(b)||^2 for kernel c^p (float64)."""
    n, m = len(a), len(b)
    kaa, kbb, kab = (a @ a.T) ** p, (b @ b.T) ** p, (a @ b.T) ** p
    return float((kaa.sum() - kaa.diagonal().sum()) / (n * (n - 1)) + (kbb.sum() - kbb.diagonal().sum()) / (m * (m - 1)) - 2 * kab.mean())


def rbf_mmd(a, b, sigmas):
    return float(tv.mmd_from_kernels(tv.rbf(a, a, sigmas), tv.rbf(b, b, sigmas), tv.rbf(a, b, sigmas)))


def control_name(prefix, n, sd, best=False):
    if best:
        return {'kf3': f'kf3_N{n}_s{sd}', 'tv_T3': f'tv_T3_N{n}_s{sd}', 'mmdlast': f'mmd_N{n}' if sd == 123 else f'as_r3_N{n}_s{sd}'}[prefix]
    if prefix == 'mmdlast':
        last = f'mmdlast_N{n}_s{sd}_final'
        return last if (oc.CONTROLS / f'{last}.json').exists() else f'mmd_N{n}'
    if prefix == 'tv_T3':
        return f'tv_T3_N{n}_s{sd}'
    return f'kf3_N{n}_s{sd}_final'


def load_params(name, n):
    p = json.load(open(oc.CONTROLS / f'{name}.json'))
    xi = torch.tensor(p['xi'], dtype=torch.float32, device=DEV) if p.get('xi') is not None else None
    return p, torch.log(torch.tensor(p['dt'], dtype=torch.float32, device=DEV)), torch.tensor(p['C'], dtype=torch.float32, device=DEV), xi


def feats_of(ctx, split, p, w, C, xi, bs=64):
    noise, labels, _ = split
    z = de.sample(ctx, noise, labels, oc.sigmas_from_w(w), C, xi, bs)
    return torch.cat([ctx['feat'](z[i:i + 100]) for i in range(0, len(z), 100)])


def anatomy(f, bank, sig_rbf):
    f, b = f.double(), bank.double()
    mom = [moment_u(f, b, q) for q in range(1, PMAX + 1)]
    cur = [math.comb(3, q) / 768 ** q * mom[q - 1] for q in (1, 2, 3)]
    nos = [math.comb(3, q) * mom[q - 1] for q in (1, 2, 3)]
    rbf_total = rbf_mmd(f, b, sig_rbf)
    rbf_terms = {f'{s:.3f}': [math.exp(-1 / s ** 2) * mom[q - 1] / (s ** (2 * q) * math.factorial(q)) for q in range(1, PMAX + 1)] for s in sig_rbf}
    rbf_sum = sum(sum(v) for v in rbf_terms.values())
    return dict(moments=mom, cubic768_terms=cur, cubic768_total=sum(cur), cubic768_mmd=float(oc.mmd2(f, b)), cubic_nos_terms=nos, cubic_nos_total=sum(nos), cubic_nos_mmd=float(oc.mmd3n(f, b)),
                rbf_total=rbf_total, rbf_terms=rbf_terms, rbf_p_le6_sum=rbf_sum, rbf_remainder=rbf_total - rbf_sum)


def grad_snr(ctx, cal, bank, cost, p, w0, C0, xi0, tvs):
    """||mean g|| / sqrt(mean ||g - mean g||^2) of the minibatch gradient of the training cost over NB random minibatches."""
    M = de.family_mask(p['family'], p['n'])
    gen = torch.Generator().manual_seed(0)
    gs = []
    for _ in range(NB):
        idx = torch.randperm(len(cal[0]), generator=gen)[:MB].to(DEV)
        w, C = w0.clone().requires_grad_(True), C0.clone().requires_grad_(True)
        xi = None if xi0 is None else xi0.clone().requires_grad_(True)
        z = oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], cal[0][idx], cal[1][idx], oc.sigmas_from_w(w), C * M, xi, grad=True)
        f = ctx['feat'](z, grad=True, chunk=2)
        loss = oc.mmd3n(f, bank) if cost == 'mmd3n' else tv.tv_loss('mmd_rbf', f, cal[1][idx].argmax(1), tvs) if cost == 'mmd_rbf' else oc.mmd2(f, bank)
        ins = [w, C] + ([] if xi is None else [xi])
        g = torch.autograd.grad(loss, ins)
        gs.append(torch.cat([v.flatten() for v in g]).double())
    g = torch.stack(gs)
    mean = g.mean(0)
    return float(mean.norm() / (g - mean).pow(2).sum(1).mean().sqrt())


def write_readme():
    rows = [json.load(open(f)) for f in sorted(KF.glob('results_N*.json'))]
    lines = ['# Kernel fix on EDM2 (K): moment anatomy and control-gradient SNR', '',
             'Moments: unbiased ||dM_p||^2 (kernel c^p, c = f.f, unit-norm DINOv2-B CLS) of the 1000 test-noise features vs the teacher bank. Shares are of the cost total (p<=3 for cubics; RBF p<=6 + remainder).',
             'SNR = ||mean g|| / sqrt(mean ||g - mean g||^2), 16 minibatches of 32 calib noises, for the cost each control was trained with (kf3: mmd3n, tv_T3: mmd_rbf, mmdlast/mmd: cubic/768).', '']
    for r in rows:
        lines += [f'## N{r["n"]}', '', '| control | trained cost | SNR | cubic/768 shares p1,p2,p3 | cubic unscaled shares p1,p2,p3 | RBF shares p1..p6, remainder | moments p1..p6 |', '|---|---|---|---|---|---|---|']
        for c in r['controls']:
            a = c['anatomy']
            sh = lambda t, tot: ', '.join(f'{v / tot:.4f}' for v in t)  # noqa: E731
            rb = [sum(v[q] for v in a['rbf_terms'].values()) for q in range(PMAX)]
            lines.append(f'| {c["control"]} | {c["cost"]} | {c["snr"]:.3f} | {sh(a["cubic768_terms"], a["cubic768_total"])} | {sh(a["cubic_nos_terms"], a["cubic_nos_total"])} | '
                         f'{", ".join(f"{v / a["rbf_total"]:.4f}" for v in rb)}, {a["rbf_remainder"] / a["rbf_total"]:.4f} | {", ".join(f"{v:.3e}" for v in a["moments"])} |')
        lines.append('')
    (KF / 'README.md').write_text('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--best', action='store_true')
    a = ap.parse_args()
    n = a.n
    ctx = oc.load_ctx(DEV)
    bank = torch.load(f'{oc.REFS}/bank.pt')['feats'].to(DEV)
    test = de.load_split(ctx, str(oc.REFS), 'test')
    test = tuple(v[:TEST_N] for v in test)
    cal = de.load_split(ctx, str(oc.REFS), 'calib')
    tvs = tv.tv_state('mmd_rbf', bank, torch.load(f'{oc.REFS}/bank.pt')['labels'].to(DEV))
    sig_rbf = tvs['sigmas']
    out = []
    for prefix, cost in (('kf3', 'mmd3n'), ('tv_T3', 'mmd_rbf'), ('mmdlast', 'mmd')):
        for sd in SEEDS:
            name = control_name(prefix, n, sd, a.best)
            p, w, C, xi = load_params(name, n)
            f = feats_of(ctx, test, p, w, C, xi)
            res = dict(control=name, cost=cost, anatomy=anatomy(f, bank, sig_rbf), snr=None if a.best else grad_snr(ctx, cal, bank, cost, p, w, C, xi, tvs))
            print(name, cost, 'snr', res['snr'], flush=True)
            out.append(res)
    json.dump(dict(n=n, rbf_sigmas=sig_rbf, controls=out), open(KF / (f'results_best_N{n}.json' if a.best else f'results_N{n}.json'), 'w'), indent=1)
    if not a.best:
        write_readme()


if __name__ == '__main__':
    main()
