"""Optimise one (h_i, c_i) schedule per sample for a group of samples; record observables."""
import json
import os
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import tyro

from ps_common import load_model, rollout, velocity_vec

ROOT = 'sit_xl2'
DEV = 'cuda'


@dataclass
class Args:
    group: int = 0
    group_size: int = 64
    iters: int = 200
    lr_w: float = 0.05
    lr_c: float = 0.02
    budget_s: float = 3000.0
    out_dir: str = f'{ROOT}/persample/groups'


def gather(refs, lo, hi):
    keys = ('noise', 'y', 'ref')
    pool = {k: torch.cat([refs['design'][k], refs['test'][k][:256]]) for k in keys}
    return {k: v[lo:hi].to(DEV) for k, v in pool.items()}


@torch.no_grad()
def observables(net, d, h0):
    x, y = d['noise'], d['y']
    b = len(x)
    t0 = torch.zeros(b, device=DEV)
    u0 = velocity_vec(net, x, t0, y)
    cond = velocity_vec(net, x, t0, y, cfg=1.0)
    gap = 2.0 * (u0 - cond)
    x1 = x + h0 * u0
    u1 = velocity_vec(net, x1, torch.full((b,), h0, device=DEV), y)
    rms = lambda a: a.flatten(1).pow(2).mean(1).sqrt()
    ref = d['ref']
    hf = ref - F.interpolate(F.avg_pool2d(ref, 2), scale_factor=2, mode='nearest')
    return dict(y=y.cpu(), u0_rms=rms(u0).cpu(), cfg_gap=rms(gap).cpu(), curv=(rms(u1 - u0) / h0).cpu(),
                ref_rms=rms(ref).cpu(), ref_hf=rms(hf).cpu())


def main(args: Args):
    os.makedirs(args.out_dir, exist_ok=True)
    refs = torch.load(f'{ROOT}/refs.pt', weights_only=False)
    shared = json.load(open(f'{ROOT}/summary.json'))['results']['optimal_N10']
    n = len(shared['h'])
    net = load_model()
    lo, hi = args.group * args.group_size, (args.group + 1) * args.group_size
    d = gather(refs, lo, hi)
    b = len(d['y'])
    obs = observables(net, d, shared['h'][0])
    h_sh = torch.tensor(shared['h'], device=DEV)
    w = torch.log(h_sh).repeat(b, 1).clone().requires_grad_(True)
    c_free = torch.tensor(shared['c'][1:], device=DEV).repeat(b, 1).clone().requires_grad_(True)
    opt = torch.optim.Adam([{'params': [w], 'lr': args.lr_w}, {'params': [c_free], 'lr': args.lr_c}])
    best = torch.full((b,), float('inf'), device=DEV)
    best_w, best_c = w.detach().clone(), c_free.detach().clone()
    init = None
    t_start = time.time()
    for it in range(args.iters + 1):
        h = torch.softmax(w, 1)
        c = torch.cat([torch.zeros(b, 1, device=DEV), c_free], 1)
        last = it == args.iters or time.time() - t_start > args.budget_s
        with torch.set_grad_enabled(not last):
            mse = (rollout(net, d['noise'], d['y'], h, c, grad=not last) - d['ref']).pow(2).flatten(1).mean(1)
        if init is None:
            init = mse.detach().clone()
        better = mse.detach() < best
        best = torch.where(better, mse.detach(), best)
        best_w[better] = w.detach()[better]
        best_c[better] = c_free.detach()[better]
        print(f'group={args.group} it={it} mean_mse={mse.mean().item():.5f} best_mean={best.mean().item():.5f} {time.time() - t_start:.1f}s', flush=True)
        if last:
            print(f'stopped at it={it}', flush=True)
            break
        opt.zero_grad(set_to_none=True)
        mse.sum().backward()
        opt.step()
    out = dict(lo=lo, hi=hi, h=torch.softmax(best_w, 1).cpu(), c=torch.cat([torch.zeros(b, 1, device=DEV), best_c], 1).cpu(),
               mse_shared=init.cpu(), mse_opt=best.cpu(), **obs)
    torch.save(out, f'{args.out_dir}/group{args.group}.pt')
    print('done', flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
