"""Three-weight sampler: x += h[(1+c+d) v_k - c v_{k-1} - d v_{k-2}]; design (h, c, d) then held-out MSE + FID-10k, same protocol as the 2-weight runs."""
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
from sit_common import DEV, ROOT, decode, fid_of, load_model, load_vae, make_pairs, velocity

OUT = f'{ROOT}/three_weight'


@dataclass
class Args:
    mode: str = 'fidelity'
    n: int = 5
    lam: float = 10.0
    mb: int = 32
    lr_h: float = 0.05
    lr_c: float = 0.02
    budget_s: float = 600.0
    batch: int = 125


def step_fn(net, x, y, v1, v2, h, c, d, t):
    v = velocity(net, x, t, y)
    return x + h * ((1.0 + c + d) * v - c * v1 - d * v2), v


def controls(w, c_free, d_free):
    z = torch.zeros(2, device=w.device)
    return torch.softmax(w, 0), torch.cat([z[:1], c_free]), torch.cat([z, d_free])


def rollout(net, x, y, w, c_free, d_free, grad):
    h, c, d = controls(w, c_free, d_free)
    t = torch.cat([torch.zeros(1, device=w.device), torch.cumsum(h, 0)[:-1]])
    v1 = v2 = torch.zeros_like(x)
    for k in range(len(h)):
        args = (net, x, y, v1, v2, h[k], c[k], d[k], t[k])
        x, v = checkpoint(step_fn, *args, use_reentrant=False) if grad else step_fn(*args)
        v2, v1 = v1, v
    return x


@torch.no_grad()
def sample(net, noise, y, p, batch):
    return torch.cat([rollout(net, noise[i:i + batch].to(DEV), y[i:i + batch].to(DEV), *p, False).cpu() for i in range(0, len(noise), batch)])


def params(n, init=None):
    if init is None:
        w, c, d = np.full(n, np.log(1.0 / n)), np.zeros(n - 1), np.zeros(n - 2)
    else:
        w, c, d = np.log(init['h']), np.array(init['c'][1:]), np.array(init['d'][2:])
    return [torch.tensor(a, dtype=torch.float32, device=DEV).requires_grad_(True) for a in (w, c, d)]


def design_fidelity(net, d, args):
    noise, y, ref = d['noise'].to(DEV), d['y'].to(DEV), d['ref'].to(DEV)
    p = params(args.n)
    opt = torch.optim.Adam([{'params': p[:1], 'lr': args.lr_h}, {'params': p[1:], 'lr': args.lr_c}])
    gen = torch.Generator().manual_seed(123)
    best, t0, it = (float('inf'), None), time.time(), 0
    while True:
        idx = torch.randperm(len(noise), generator=gen)[:args.mb].to(DEV)
        opt.zero_grad(set_to_none=True)
        (rollout(net, noise[idx], y[idx], *p, True) - ref[idx]).pow(2).mean().backward()
        opt.step()
        it += 1
        done = time.time() - t0 > args.budget_s
        if it % 10 == 0 or done:
            q = [a.detach() for a in p]
            full = float((sample(net, noise, y, q, args.batch) - ref.cpu()).pow(2).mean())
            print(f'it={it} design_mse={full:.5f} {time.time() - t0:.0f}s', flush=True)
            if full < best[0]:
                best = (full, [a.clone() for a in q])
        if done:
            return best[1], dict(design_mse=best[0], iters=it)


def design_distribution(net, d, args):
    noise, y, ref = d['noise'].to(DEV), d['y'].to(DEV), d['ref'].to(DEV)
    vae, dino = load_vae(), load_dino()
    bank = bank_feats(dino)
    p = params(args.n, json.load(open(f'{OUT}/controls/fidelity_N{args.n}.json')))
    opt = torch.optim.Adam([{'params': p[:1], 'lr': args.lr_h}, {'params': p[1:], 'lr': args.lr_c}])
    tr, val = len(noise) - 128, slice(len(noise) - 128, len(noise))

    def val_terms(q):
        with torch.no_grad():
            z = rollout(net, noise[val], y[val], *q, False)
            return (z - ref[val]).pow(2).mean().item(), mmd2(feats_nograd(vae, dino, z), bank).item()

    mse0, mmd0 = val_terms([a.detach() for a in p])
    mmd0 = max(abs(mmd0), 1e-6)
    gen = torch.Generator().manual_seed(123)
    best, t0, it = (1.0 + args.lam, [a.detach().clone() for a in p]), time.time(), 0
    while True:
        idx = torch.randperm(tr, generator=gen)[:args.mb].to(DEV)
        opt.zero_grad(set_to_none=True)
        z = rollout(net, noise[idx], y[idx], *p, True)
        ((z - ref[idx]).pow(2).mean() / mse0 + args.lam * mmd2(feats_grad(vae, dino, z), bank) / mmd0).backward()
        opt.step()
        it += 1
        done = time.time() - t0 > args.budget_s
        if it % 10 == 0 or done:
            q = [a.detach() for a in p]
            m, g = val_terms(q)
            jv = m / mse0 + args.lam * g / mmd0
            print(f'it={it} val_mse={m:.5f} val_mmd2={g:.6f} val_J={jv:.4f} {time.time() - t0:.0f}s', flush=True)
            if jv < best[0]:
                best = (jv, [a.clone() for a in q])
        if done:
            return best[1], dict(val_J=best[0], iters=it)


def main(args: Args):
    net = load_model()
    refs = torch.load(f'{ROOT}/refs.pt')
    name = f'fidelity_N{args.n}' if args.mode == 'fidelity' else f'lambda{args.lam:g}_N{args.n}'
    q, info = (design_fidelity if args.mode == 'fidelity' else design_distribution)(net, refs['design'], args)
    h, c, d = (a.cpu().numpy().astype(np.float64).tolist() for a in controls(*q))
    json.dump(dict(h=h, c=c, d=d, **info), open(f'{OUT}/controls/{name}.json', 'w'), indent=1)
    print(name, 'h', np.round(h, 3), 'c', np.round(c, 3), 'd', np.round(d, 3), flush=True)
    test = refs['test']
    mse = float((sample(net, test['noise'], test['y'], q, args.batch) - test['ref']).pow(2).flatten(1).mean(1).mean())
    noise, y = make_pairs(2, 10000, balanced=True)
    fid = fid_of(decode(load_vae(), sample(net, noise, y, q, args.batch)))
    print(f'{name} held-out mse {mse:.5f} fid10k {fid:.3f}', flush=True)
    json.dump(dict(h=h, c=c, d=d, mse=mse, fid=fid, **info), open(f'{OUT}/results/{name}.json', 'w'), indent=1)


if __name__ == '__main__':
    main(tyro.cli(Args))
