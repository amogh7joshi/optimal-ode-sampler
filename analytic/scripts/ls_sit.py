"""SiT-XL/2 (g1375c4) final-step analysis: exact LS on the trained ours3 control's final row + correctable residual fraction per column family; run with SIT_GUIDANCE=g1375c4."""
import argparse
import functools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, 'results/experiments/sit_xl2/scripts')
sys.path.insert(0, 'results/experiments/sit_xl2/controlled/scripts')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import ls_core
import sit_common
from design import rollout as design_rollout
from sit_common import DEV, ROOT, load_model, velocity

Z = Path('analytic')
CTL = Path(ROOT) / 'controlled/controls'


def velocity_at(t, net, x, y):
    return velocity(net, x, t, y)


def time_derivative(net, x, t, y):
    """Exact local d v(x, t)/dt at fixed x (forward-mode AD; math SDPA so the attention has a jvp rule)."""
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        return torch.func.jvp(functools.partial(velocity_at, net=net, x=x, y=y), (t,), (torch.ones_like(t),))[1]


@torch.no_grad()
def fd_check(net, x, t, y, td_prod, tf32):
    """Central differences at several step sizes vs the jvp, with TF32 on (production) or off (exact fp32); TF32 noise swamps small-step differences."""
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf32
    td = time_derivative(net, x, t, y)
    out = dict(jvp_vs_production_rel=float((td - td_prod).norm() / td_prod.norm()))
    for d in (1e-2, 3e-3, 1e-3):
        fd = (velocity(net, x, t + d, y) - velocity(net, x, t - d, y)) / (2 * d)
        out[f'fd_{d:g}_rel'] = float((fd - td).norm() / td.norm())
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags
    return out


@torch.no_grad()
def trajectory(net, noise, y, dt, C, batch, check):
    """Same arithmetic as design.rollout, keeping x_{N-1}, all evaluations and the time derivative at the final evaluation."""
    n = len(dt)
    t = torch.cat([torch.zeros(1, device=DEV), torch.cumsum(dt, 0)[:-1]])
    out = dict(xprev=[], ev=[[] for _ in range(n)], tder=[], xN=[])
    info = {}
    for b in range(0, len(noise), batch):
        x, yy = noise[b:b + batch].to(DEV), y[b:b + batch].to(DEV)
        vs = []
        for i in range(n):
            vs.append(velocity(net, x, t[i], yy))
            if i == n - 1:
                xprev = x
            wts = torch.cat([C[i, :i], (1.0 - C[i, :i].sum()).view(1)])
            x = x + dt[i] * sum(wts[j] * vs[j] for j in range(i + 1))
        td = time_derivative(net, xprev, t[n - 1].clone(), yy)
        if check and b == 0:
            ref_x = design_rollout(net, noise[:batch].to(DEV), yy, torch.log(dt), C, False)
            info = dict(maxdiff_vs_design_rollout=float((ref_x - x).abs().max()), jvp_vs_fd_tf32=fd_check(net, xprev, t[n - 1].clone(), yy, td, True),
                        jvp_vs_fd_fp32=fd_check(net, xprev, t[n - 1].clone(), yy, td, False))
        out['xprev'].append(xprev.cpu())
        out['xN'].append(x.cpu())
        out['tder'].append(td.cpu())
        for j in range(n):
            out['ev'][j].append(vs[j].cpu())
    return {k: (torch.cat(v) if k != 'ev' else [torch.cat(e) for e in v]) for k, v in out.items()}, info


def system(tr, ref, h, C_last):
    """r = ref - (x_{N-1} + h v_{N-1}); b_j = h (v_j - v_{N-1}); t column = h dv/dt; also the reconstruction error of the actual final step."""
    g = lambda a: a.to(DEV, torch.float64).reshape(-1)
    last = g(tr['ev'][-1])
    base = g(tr['xprev']) + h * last
    hist = {j: h * (g(tr['ev'][j]) - last) for j in range(len(tr['ev']) - 1)}
    rec = base + sum(float(C_last[j]) * hist[j] for j in hist)
    return dict(r=g(ref) - base, hist=hist, tcol=h * g(tr['tder'])), float((rec - g(tr['xN'])).abs().max())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ns', default='3,4,5,10')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--batch', type=int, default=100)
    p.add_argument('--tag', default='')
    a = p.parse_args()
    assert sit_common.GUIDANCE == 'g1375c4', sit_common.GUIDANCE
    net = load_model()
    cal = torch.load(f'{ROOT}/controlled/refs_calib_g1375c4.pt')['calib']
    tst = torch.load(f'{ROOT}/refs_test_g1375c4.pt')['test']
    lim = a.limit or len(cal['noise'])
    splits = {s: {k: d[k][:lim] for k in ('noise', 'y', 'ref')} for s, d in (('calib', cal), ('test', tst))}
    results = dict(model='SiT-XL/2 g1375c4', limit=lim, columns='b_j = h (v_j - v_{N-1}), coefficient u_j = C[N-1, j]; t column = h dv/dt(x_{N-1}, t_{N-1}) (forward-mode jvp)')
    for n in [int(s) for s in a.ns.split(',')]:
        ctl = json.load(open(CTL / f'g1375c4_s_mse_N{n}.json'))
        conds = dict(trained=(torch.tensor(ctl['dt'], device=DEV), torch.tensor(ctl['C'], device=DEV)),
                     uniform=(torch.full((n,), 1.0 / n, device=DEV), torch.zeros(n, n, device=DEV)))
        results[f'N{n}'] = {}
        for cname, (dt, C) in conds.items():
            sysd, meta = {}, dict(dt=dt.tolist())
            for sname, d in splits.items():
                t0 = time.time()
                tr, info = trajectory(net, d['noise'], d['y'], dt, C, a.batch, sname == 'calib')
                torch.cuda.synchronize()
                sysd[sname], recerr = system(tr, d['ref'], float(dt[-1]), C[n - 1].tolist())
                meta[sname] = dict(rollout_s=time.time() - t0, nfe=lim * n, jvp_evals=lim, final_step_recon_maxabs=recerr, **info)
                del tr
            res = ls_core.analyse(sysd['calib'], sysd['test'], n, trained_u=C[n - 1].tolist() if cname == 'trained' else None)
            res['meta'] = meta
            if cname == 'trained':
                res['trained_json'] = dict(test_mse=ctl.get('test_mse'), iters=ctl.get('iters'), budget_s=ctl.get('budget_s'), mb=ctl.get('mb'))
                u = res['families']['3v']['u']
                if not a.limit:
                    new = {k: v for k, v in ctl.items() if k != 'log'}
                    new['C'] = [list(row) for row in ctl['C']]
                    for jj, j in enumerate(ls_core.families(n)['3v']):
                        new['C'][n - 1][j] = u[jj]
                    new.update(name=f'g1375c4_s_mse_ls_N{n}', objective='mse_final_step_ls', ls_from=f'g1375c4_s_mse_N{n}', test_mse=res['families']['3v']['test']['mse_after'],
                               ls_note='final row replaced by the exact calib least-squares solution (QR, float64) conditioned on the trained steps 0..N-2')
                    json.dump(new, open(CTL / f'g1375c4_s_mse_ls_N{n}.json', 'w'), indent=1)
            results[f'N{n}'][cname] = res
            f = res['families']
            print(f'N{n} {cname} ' + ' '.join(f"{k}:{v['eta']:.4f}/{v['test']['eta']:.4f}" for k, v in f.items()), meta['calib'], flush=True)
            del sysd
            torch.cuda.empty_cache()
    json.dump(ls_core.numpy_safe(results), open(Z / f"results_sit{a.tag}{'_check' if a.limit else ''}.json", 'w'), indent=1)


if __name__ == '__main__':
    main()
