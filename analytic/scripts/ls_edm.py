"""EDM CIFAR-10 final-step analysis (data-prediction Adams form): exact LS on the trained ours3 control's final row + correctable residual fraction per column family."""
import argparse
import functools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, 'results/experiments/edm_cifar/scripts')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

import edm_common as ec
import ls_core
import oc_edm

DEV = 'cuda'
Z = Path('analytic')


class PlainAttentionOp:
    """Forward-identical replacement of EDM's AttentionOp (a custom autograd.Function without a jvp rule) so forward-mode AD works."""

    @staticmethod
    def apply(q, k):
        return torch.einsum('ncq,nck->nqk', q.to(torch.float32), (k / np.sqrt(k.shape[1])).to(torch.float32)).softmax(dim=2).to(q.dtype)


def patch_attention(net):
    for m in net.modules():
        if type(m).__name__ == 'UNetBlock':
            type(m).forward.__globals__['AttentionOp'] = PlainAttentionOp


def denoise_at(log_s, net, x):
    return oc_edm.denoise(net, x, log_s.exp())


def logsigma_derivative(net, x, s):
    """Exact local dD(x, sigma)/d log sigma at fixed x (forward-mode AD)."""
    with torch.no_grad():
        ls = s.log().clone()
        return torch.func.jvp(functools.partial(denoise_at, net=net, x=x), (ls,), (torch.ones_like(ls),))[1]


@torch.no_grad()
def fd_check(net, x, s, td_prod, tf32):
    """Central differences in log sigma at several step sizes vs the jvp, with TF32 on (cudnn default) or off (exact fp32)."""
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf32
    td = logsigma_derivative(net, x, s)
    out = dict(jvp_vs_production_rel=float((td - td_prod).norm() / td_prod.norm()), production_tf32=flags)
    for d in (1e-2, 3e-3, 1e-3):
        fd = (oc_edm.denoise(net, x, s * np.exp(d)) - oc_edm.denoise(net, x, s * np.exp(-d))) / (2 * d)
        out[f'fd_{d:g}_rel'] = float((fd - td).norm() / td.norm())
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags
    return out


@torch.no_grad()
def trajectory(net, noise, sig, C, batch, check):
    """Same arithmetic as oc_edm.rollout, keeping x_{N-1}, all D_j and dD/dlog sigma at the final evaluation."""
    n = len(sig) - 1
    out = dict(xprev=[], ev=[[] for _ in range(n)], tder=[], xN=[])
    info = {}
    for b in range(0, len(noise), batch):
        lat = noise[b:b + batch].to(DEV)
        x = lat * sig[0]
        ds = []
        for i in range(n):
            ds.append(oc_edm.denoise(net, x, sig[i]))
            if i == n - 1:
                xprev = x
            wts = torch.cat([C[i, :i], (1.0 - C[i, :i].sum()).view(1)])
            dhat = sum(wts[j] * ds[j] for j in range(i + 1))
            r = sig[i + 1] / sig[i]
            x = r * x + (1.0 - r) * dhat
        td = logsigma_derivative(net, xprev, sig[n - 1])
        if check and b == 0:
            ref_x = oc_edm.rollout(net, lat, sig, C)
            info = dict(maxdiff_vs_oc_edm_rollout=float((ref_x - x).abs().max()), jvp_vs_fd_tf32=fd_check(net, xprev, sig[n - 1], td, True),
                        jvp_vs_fd_fp32=fd_check(net, xprev, sig[n - 1], td, False))
        out['xprev'].append(xprev.cpu())
        out['xN'].append(x.cpu())
        out['tder'].append(td.cpu())
        for j in range(n):
            out['ev'][j].append(ds[j].cpu())
    return {k: (torch.cat(v) if k != 'ev' else [torch.cat(e) for e in v]) for k, v in out.items()}, info


def system(tr, ref, rho, C_last):
    """c = 1 - s_N/s_{N-1}; r = ref - (rho x_{N-1} + c D_{N-1}); b_j = c (D_j - D_{N-1}); t column = c dD/dlog sigma."""
    g = lambda a: a.to(DEV, torch.float64).reshape(-1)
    c = 1.0 - rho
    last = g(tr['ev'][-1])
    base = rho * g(tr['xprev']) + c * last
    hist = {j: c * (g(tr['ev'][j]) - last) for j in range(len(tr['ev']) - 1)}
    rec = base + sum(float(C_last[j]) * hist[j] for j in hist)
    return dict(r=g(ref) - base, hist=hist, tcol=c * g(tr['tder'])), float((rec - g(tr['xN'])).abs().max())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ns', default='3,4,5,10')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--batch', type=int, default=250)
    a = p.parse_args()
    net = ec.load_net()
    patch_attention(net)
    splits = {s: torch.load(oc_edm.REFS / f'{s}.pt') for s in ('calib', 'test')}
    lim = a.limit or len(splits['calib']['noise'])
    splits = {s: {k: d[k][:lim] for k in ('noise', 'ref')} for s, d in splits.items()}
    results = dict(model='EDM CIFAR-10 uncond VP', limit=lim, uniform='ddimlsnr: uniform log-sigma steps 80 -> 0.002, C = 0',
                   columns='b_j = (1 - s_N/s_{N-1}) (D_j - D_{N-1}), coefficient u_j = C[N-1, j]; t column = (1 - s_N/s_{N-1}) dD/dlog sigma (forward-mode jvp)')
    for n in [int(s) for s in a.ns.split(',')]:
        ctl, sig_tr, C_tr = oc_edm.load_control(f's_mse_N{n}')
        assert ctl.get('xi') is None
        w_u, C_u = oc_edm.init_params('ddimlsnr', n)
        conds = dict(trained=(sig_tr, C_tr), uniform=(oc_edm.sigmas_from_w(torch.tensor(w_u, dtype=torch.float32, device=DEV)), torch.tensor(C_u, dtype=torch.float32, device=DEV)))
        results[f'N{n}'] = {}
        for cname, (sig, C) in conds.items():
            sysd, meta = {}, dict(sigmas=sig.tolist())
            rho = float(sig[n] / sig[n - 1])
            for sname, d in splits.items():
                t0 = time.time()
                tr, info = trajectory(net, d['noise'], sig, C, a.batch, sname == 'calib')
                torch.cuda.synchronize()
                sysd[sname], recerr = system(tr, d['ref'], rho, C[n - 1].tolist())
                meta[sname] = dict(rollout_s=time.time() - t0, nfe=lim * n, jvp_evals=lim, final_step_recon_maxabs=recerr, **info)
                del tr
            res = ls_core.analyse(sysd['calib'], sysd['test'], n, trained_u=C[n - 1].tolist() if cname == 'trained' else None)
            res['meta'] = meta
            if cname == 'trained':
                res['trained_json'] = dict(val_best_raw=ctl.get('val_best_raw'), test_mse=ctl.get('test_mse'), iters=ctl.get('iters'), budget_s=ctl.get('budget_s'), mb=ctl.get('mb'))
                u = res['families']['3v']['u']
                if not a.limit:
                    new = {k: v for k, v in ctl.items() if k != 'log'}
                    new['C'] = [list(row) for row in ctl['C']]
                    for jj, j in enumerate(ls_core.families(n)['3v']):
                        new['C'][n - 1][j] = u[jj]
                    new.update(name=f's_mse_ls_N{n}', objective='mse_final_step_ls', ls_from=f's_mse_N{n}', test_mse=res['families']['3v']['test']['mse_after'],
                               ls_note='final row replaced by the exact calib least-squares solution (QR, float64) conditioned on the trained steps 0..N-2')
                    json.dump(new, open(oc_edm.CONTROLS / f's_mse_ls_N{n}.json', 'w'), indent=1)
            results[f'N{n}'][cname] = res
            f = res['families']
            print(f'N{n} {cname} ' + ' '.join(f"{k}:{v['eta']:.4f}/{v['test']['eta']:.4f}" for k, v in f.items()), meta['calib'], flush=True)
            del sysd
            torch.cuda.empty_cache()
    json.dump(ls_core.numpy_safe(results), open(Z / f"results_edm{'_check' if a.limit else ''}.json", 'w'), indent=1)


if __name__ == '__main__':
    main()
