"""G5 moment anatomy + gradient SNR and G6 costate decomposition on the RBF-trained control v6rbf_N<n>_s123_{final,ema} (EDM2). Usage: g5_g6.py g5|g6 --n N."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

X = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(X / 'kernel_fix' / 'scripts'))
sys.path.insert(0, str(X / 'pmp' / 'scripts'))
import kernel_analysis as ka  # noqa: E402
import pmp_measure as pm  # noqa: E402

oc, de, tv = ka.oc, ka.de, ka.tv
DEV = 'cuda'
OUT = X / 'amogh_list'
VARIANTS = ('final', 'ema')


def cos_rows(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)


def g5(n):
    ctx = oc.load_ctx(DEV)
    b = torch.load(f'{oc.REFS}/bank.pt')
    bank = b['feats'].to(DEV)
    test = tuple(v[:ka.TEST_N] for v in de.load_split(ctx, str(oc.REFS), 'test'))
    cal = de.load_split(ctx, str(oc.REFS), 'calib')
    tvs = tv.tv_state('mmd_rbf', bank, b['labels'].to(DEV))
    out = []
    for v in VARIANTS:
        name = f'v6rbf_N{n}_s123_{v}'
        p, w, C, xi = ka.load_params(name, n)
        f = ka.feats_of(ctx, test, p, w, C, xi)
        res = dict(control=name, cost='mmd_rbf', anatomy=ka.anatomy(f, bank, tvs['sigmas']), snr=ka.grad_snr(ctx, cal, bank, 'mmd_rbf', p, w, C, xi, tvs))
        print(name, 'snr', res['snr'], flush=True)
        out.append(res)
    json.dump(dict(n=n, rbf_sigmas=tvs['sigmas'], controls=out), open(OUT / f'g5_N{n}.json', 'w'), indent=1)


def terminals(ctx, z, ref, fs, tvs):
    f = fs.float().requires_grad_(True)
    sg, bank = tvs['sigmas'], tvs['bank']
    m = len(f)
    kaa = tv.rbf(f, f, sg)
    obj_rep = (kaa.sum() - kaa.diagonal().sum()) / (m * (m - 1))
    obj_att = -2 * tv.rbf(f, bank, sg).mean()
    g_rep = torch.autograd.grad(obj_rep, f, retain_graph=True)[0]
    g_att = torch.autograd.grad(obj_att, f)[0]
    d = z - ref
    return dict(mse=2 * d / d.numel(), rbf=pm.feat_vjp(ctx, z, g_rep + g_att), rep=pm.feat_vjp(ctx, z, g_rep), att=pm.feat_vjp(ctx, z, g_att)), dict(J_rbf=float(tv.tv_loss('mmd_rbf', fs, None, tvs)), g_norm_rep=float(g_rep.norm()), g_norm_att=float(g_att.norm()), g_cos_rep_att=pm.cosine(g_rep, g_att))


def g6(n, nsamp=128, bs=16):
    ctx = oc.load_ctx(DEV)
    b = torch.load(f'{oc.REFS}/bank.pt')
    bank = b['feats'].to(DEV)
    noise, labels, ref = (v[:nsamp] for v in de.load_split(ctx, str(oc.REFS), 'test'))
    tvs = tv.tv_state('mmd_rbf', bank, b['labels'].to(DEV))
    res = {}
    for v in VARIANTS:
        name = f'v6rbf_N{n}_s123_{v}'
        l0, C0, xi0, _ = pm.load_control(name)
        N = len(xi0)
        l, C, xi = (torch.tensor(a, dtype=torch.float32, device=DEV).requires_grad_(True) for a in (l0, C0, xi0))
        z = pm.final_latents(ctx, noise, labels, l.detach(), C.detach(), xi.detach(), bs)
        T, info = terminals(ctx, z, ref, ctx['feat'](z), tvs)
        keys = list(T)
        sc = {k: pm.RMS / max(float(T[k].pow(2).mean().sqrt()), 1e-30) for k in keys}
        cos_step = {p: np.zeros(N + 1) for p in ('rbf_mse', 'rep_att', 'rbf_rep', 'rbf_att')}
        nrm = {k: np.zeros(N + 1) for k in keys}
        ctrl = {k: np.zeros(N + 1 + N * N + N) for k in keys}
        for i0 in range(0, nsamp, bs):
            sl = slice(i0, i0 + bs)
            xs, _, _ = pm.rollout(ctx, noise[sl], labels[sl], l, C, xi, True)
            lam = {}
            for k in keys:
                g = torch.autograd.grad(xs[N], xs[:N] + [l, C, xi], grad_outputs=T[k][sl] * sc[k], retain_graph=True, allow_unused=True)
                g = [None if a is None else a.double() / sc[k] for a in g]
                lam[k] = [a.float() for a in g[:N]] + [T[k][sl]]
                ctrl[k] += torch.cat([g[-3].flatten(), torch.tril(g[-2], -1).flatten(), g[-1].flatten()]).cpu().numpy()
                for j in range(N + 1):
                    nrm[k][j] += float(lam[k][j].flatten(1).norm(dim=1).sum())
            for j in range(N + 1):
                for p, (a, c) in dict(rbf_mse=('rbf', 'mse'), rep_att=('rep', 'att'), rbf_rep=('rbf', 'rep'), rbf_att=('rbf', 'att')).items():
                    cos_step[p][j] += float(cos_rows(lam[a][j], lam[c][j]).sum())
            print(name, 'chunk', i0 + bs, flush=True)
        cn = lambda a, c: float(ctrl[a] @ ctrl[c] / (np.linalg.norm(ctrl[a]) * np.linalg.norm(ctrl[c]) + 1e-30))  # noqa: E731
        res[v] = dict(control=name, N=N, n=nsamp, **info, per_step_cos={k: (a / nsamp).tolist() for k, a in cos_step.items()}, per_step_mean_norm={k: (a / nsamp).tolist() for k, a in nrm.items()},
                      ctrl_cos_rbf_mse=cn('rbf', 'mse'), ctrl_cos_rep_att=cn('rep', 'att'), ctrl_norm={k: float(np.linalg.norm(a)) for k, a in ctrl.items()}, ctrl_sum_resid=float(np.linalg.norm(ctrl['rep'] + ctrl['att'] - ctrl['rbf']) / max(np.linalg.norm(ctrl['rbf']), 1e-30)))
    json.dump(res, open(OUT / f'g6_N{n}.json', 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('which', choices=['g5', 'g6'])
    ap.add_argument('--n', type=int, required=True)
    a = ap.parse_args()
    (g5 if a.which == 'g5' else g6)(a.n)


if __name__ == '__main__':
    main()
