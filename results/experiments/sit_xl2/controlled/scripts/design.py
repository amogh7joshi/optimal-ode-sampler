"""Controlled design: same data, optimiser, budget and costs for every solver family; only the history mask of the Adams-form weights differs.
x_{i+1} = x_i + dt_i [ sum_{j<i} C_ij v_j + (1 - sum_{j<i} C_ij) v_i ],  dt = softmax(w).  Families: ours2 (j=i-1), ours3 (j=i-1,i-2), dss (all j<i); ablations: tonly (timesteps learned, weights fixed at Euler), wonly (ours3 weights learned, uniform timesteps)."""
import json
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, 'sit_xl2/scripts')
sys.path.insert(0, 'sit_xl2/distribution/scripts')

import numpy as np
import torch
import tyro
from torch.utils.checkpoint import checkpoint

from dist_common import bank_feats, feats_grad, feats_nograd, load_dino, mmd2
from sit_common import DEV, ROOT, load_model, load_vae, velocity

OUT = f'{ROOT}/controlled'


@dataclass
class Args:
    family: str = 'ours2'
    n: int = 5
    stage: str = 'fid'
    lam: float = 10.0
    mb: int = 32
    lr_h: float = 0.05
    lr_c: float = 0.02
    budget_s: float = 1200.0
    batch: int = 128


def mask(family, n):
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            if family == 'tonly':
                continue
            if family == 'dss' or i - j == 1 or (family in ('ours3', 'wonly') and i - j == 2):
                m[i, j] = 1.0
    return torch.tensor(m, dtype=torch.float32, device=DEV)


def rollout(net, x, y, w, C, grad):
    dt = torch.softmax(w, 0)
    t = torch.cat([torch.zeros(1, device=w.device), torch.cumsum(dt, 0)[:-1]])
    vs = []
    for i in range(len(dt)):
        vs.append(checkpoint(velocity, net, x, t[i], y, use_reentrant=False) if grad else velocity(net, x, t[i], y))
        wts = torch.cat([C[i, :i], (1.0 - C[i, :i].sum()).view(1)])
        x = x + dt[i] * sum(wts[j] * vs[j] for j in range(i + 1))
    return x


@torch.no_grad()
def sample(net, noise, y, w, C, batch):
    return torch.cat([rollout(net, noise[i:i + batch].to(DEV), y[i:i + batch].to(DEV), w, C, False).cpu() for i in range(0, len(noise), batch)])


def mse(net, s, w, C, batch):
    return float((sample(net, s['noise'], s['y'], w, C, batch) - s['ref']).pow(2).mean())


def main(args: Args):
    net = load_model()
    d = torch.load(f'{OUT}/refs_calib.pt')
    cal, val = d['calib'], d['val']
    M = mask(args.family, args.n)
    name = f'{args.family}_N{args.n}_{args.stage}'
    if args.stage == 'fid':
        w = torch.full((args.n,), float(np.log(1.0 / args.n)), device=DEV)
        Cf = torch.zeros(args.n, args.n, device=DEV)
    else:
        init = json.load(open(f'{OUT}/controls/{args.family}_N{args.n}_fid.json'))
        w = torch.tensor(np.log(init['dt']), dtype=torch.float32, device=DEV)
        Cf = torch.tensor(init['C'], dtype=torch.float32, device=DEV)
    w.requires_grad_(args.family != 'wonly')
    Cf.requires_grad_(True)
    opt = torch.optim.Adam(([{'params': [w], 'lr': args.lr_h}] if args.family != 'wonly' else []) + [{'params': [Cf], 'lr': args.lr_c}])
    noise, y, ref = cal['noise'].to(DEV), cal['y'].to(DEV), cal['ref'].to(DEV)
    if args.stage == 'dist':
        vae, dino = load_vae(), load_dino()
        bank = bank_feats(dino)
        vn, vy, vr = val['noise'][:128].to(DEV), val['y'][:128].to(DEV), val['ref'][:128].to(DEV)

        def val_terms(wd, Cd):
            with torch.no_grad():
                z = rollout(net, vn, vy, wd, Cd, False)
                return (z - vr).pow(2).mean().item(), mmd2(feats_nograd(vae, dino, z), bank).item()

        mse0, mmd0 = val_terms(w.detach(), (Cf * M).detach())
        mmd0 = max(abs(mmd0), 1e-6)
    gen = torch.Generator().manual_seed(123)
    best, t0, it, log = (float('inf'), None, None), time.time(), 0, []
    while True:
        idx = torch.randperm(len(noise), generator=gen)[:args.mb].to(DEV)
        opt.zero_grad(set_to_none=True)
        z = rollout(net, noise[idx], y[idx], w, Cf * M, True)
        loss = (z - ref[idx]).pow(2).mean()
        if args.stage == 'dist':
            loss = loss / mse0 + args.lam * mmd2(feats_grad(vae, dino, z), bank) / mmd0
        loss.backward()
        opt.step()
        it += 1
        done = time.time() - t0 > args.budget_s
        if it % 10 == 0 or done:
            wd, Cd = w.detach().clone(), (Cf * M).detach().clone()
            if args.stage == 'fid':
                score = mse(net, val, wd, Cd, args.batch)
            else:
                m, g = val_terms(wd, Cd)
                score = m / mse0 + args.lam * g / mmd0
            log.append((it, float(loss), score))
            print(f'{name} it={it} loss={float(loss):.5f} val={score:.5f} {time.time() - t0:.0f}s', flush=True)
            if score < best[0]:
                best = (score, wd, Cd)
        if done:
            break
    _, wd, Cd = best
    test = torch.load(f'{ROOT}/refs.pt')['test']
    res = dict(family=args.family, n=args.n, stage=args.stage, lam=args.lam if args.stage == 'dist' else 0.0,
               n_params=int((0 if args.family == 'wonly' else args.n) + M.sum().item()), calib_noises=len(noise), budget_s=args.budget_s, iters=it, val_best=best[0],
               dt=torch.softmax(wd, 0).tolist(), C=Cd.tolist(), test_mse=mse(net, test, wd, Cd, args.batch), log=log)
    json.dump(res, open(f'{OUT}/controls/{name}.json', 'w'), indent=1)
    print(name, 'params', res['n_params'], 'test_mse', round(res['test_mse'], 5), 'dt', np.round(res['dt'], 3), flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
