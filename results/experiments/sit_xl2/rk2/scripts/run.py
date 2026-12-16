"""Two-stage explicit Runge-Kutta sampler at 10 NFE (5 steps): k2 = v(t + a h, x + a h k1), x += h[(1-b) k1 + b k2]; Heun baseline or optimal (h, a, b)."""
import json
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, 'sit_xl2/scripts')

import numpy as np
import torch
import tyro
from torch.utils.checkpoint import checkpoint

from sit_common import DEV, ROOT, decode, fid_of, load_model, load_vae, make_pairs, velocity

OUT = f'{ROOT}/rk2'


@dataclass
class Args:
    mode: str = 'heun'
    steps: int = 5
    mb: int = 32
    lr_h: float = 0.05
    lr_c: float = 0.02
    budget_s: float = 900.0
    batch: int = 125


def step_fn(net, x, y, h, a, b, t):
    k1 = velocity(net, x, t, y)
    k2 = velocity(net, x + a * h * k1, t + a * h, y)
    return x + h * ((1.0 - b) * k1 + b * k2)


def rollout(net, x, y, w, a, b, grad):
    h = torch.softmax(w, 0)
    t = torch.cat([torch.zeros(1, device=w.device), torch.cumsum(h, 0)[:-1]])
    for k in range(len(h)):
        args = (net, x, y, h[k], a[k], b[k], t[k])
        x = checkpoint(step_fn, *args, use_reentrant=False) if grad else step_fn(*args)
    return x


@torch.no_grad()
def sample(net, noise, y, p, batch):
    return torch.cat([rollout(net, noise[i:i + batch].to(DEV), y[i:i + batch].to(DEV), *p, False).cpu() for i in range(0, len(noise), batch)])


def heun(n):
    return [torch.tensor(v, dtype=torch.float32, device=DEV) for v in (np.full(n, np.log(1.0 / n)), np.ones(n), np.full(n, 0.5))]


def design(net, d, args):
    noise, y, ref = d['noise'].to(DEV), d['y'].to(DEV), d['ref'].to(DEV)
    p = [v.clone().requires_grad_(True) for v in heun(args.steps)]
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
            q = [v.detach() for v in p]
            full = float((sample(net, noise, y, q, args.batch) - ref.cpu()).pow(2).mean())
            print(f'it={it} design_mse={full:.5f} {time.time() - t0:.0f}s', flush=True)
            if full < best[0]:
                best = (full, [v.clone() for v in q])
        if done:
            return best[1], dict(design_mse=best[0], iters=it)


def main(args: Args):
    net = load_model()
    refs = torch.load(f'{ROOT}/refs.pt')
    q, info = (heun(args.steps), {}) if args.mode == 'heun' else design(net, refs['design'], args)
    ctrl = dict(h=torch.softmax(q[0], 0).tolist(), a=q[1].tolist(), b=q[2].tolist())
    print(args.mode, {k: np.round(v, 3) for k, v in ctrl.items()}, flush=True)
    test = refs['test']
    mse = float((sample(net, test['noise'], test['y'], q, args.batch) - test['ref']).pow(2).flatten(1).mean(1).mean())
    noise, y = make_pairs(2, 10000, balanced=True)
    fid = fid_of(decode(load_vae(), sample(net, noise, y, q, args.batch)))
    print(f'{args.mode} nfe={2 * args.steps} held-out mse {mse:.5f} fid10k {fid:.3f}', flush=True)
    json.dump(dict(nfe=2 * args.steps, mse=mse, fid=fid, **ctrl, **info), open(f'{OUT}/results/{args.mode}_nfe{2 * args.steps}.json', 'w'), indent=1)


if __name__ == '__main__':
    main(tyro.cli(Args))
