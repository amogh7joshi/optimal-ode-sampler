"""Our Adams-form design ported to FlowDCN-XL (from sit_xl2/controlled/scripts/design2.py, ours3 family: dt = softmax(w), C free on j=i-1,i-2).
Objectives mse | mmd (DINOv2 teacher-bank MMD of dist_common). --xi adds evaluation-time controls: the network is evaluated at clamp(t_k + xi_k, 0, 1)
while the integration grid t_k stays as is (GS time-shift idea). Single stage from Euler (uniform t, C=0, xi=0). Writes F/controlled/controls/<name>.json for gen_arm_fdcn.py arm ctl_<name>."""
import json
import os
import sys
import time
from dataclasses import dataclass

os.environ['SIT_GUIDANCE'] = 'g1375c4'
sys.path.insert(0, 'flowdcn/scripts')
sys.path.insert(0, 'sit_xl2/scripts')
sys.path.insert(0, 'sit_xl2/distribution/scripts')
sys.path.insert(0, 'sit_xl2/controlled/scripts')
sys.path.insert(0, 'edm2_img512/amogh_list/scripts')

import numpy as np
import torch
import tyro
from torch.utils.checkpoint import checkpoint

import flowdcn_common as fc
from design import mask
from dist_common import feats_grad, feats_nograd, load_dino, mmd2
from rbf_cost import rbf_mmd2, rbf_state
from sit_common import load_vae

C_DIR = f'{fc.F}/controlled'
DEV = fc.DEV


@dataclass
class Args:
    name: str = 'test'
    n: int = 5
    objective: str = 'mmd'
    xi: bool = False
    seed: int = 123
    mb: int = 16
    lr_h: float = 0.05
    lr_c: float = 0.02
    lr_xi: float = 0.01
    budget_s: float = 1440.0
    val_every: int = 20
    n_val: int = 128
    batch: int = 125
    variants: bool = False
    ema_decay: float = 0.95
    snap_iters: str = '30'


def write_variant(res, tag, w, C, xi):
    """Sibling control <name>_<tag>.json with the given controls (test metrics belong to the best iterate and are dropped)."""
    v = {k: x for k, x in res.items() if not k.startswith('test_') and k != 'log'}
    v.update(name=f"{res['name']}_{tag}", variant=tag, dt=torch.softmax(w, 0).tolist(), C=C.tolist(), xi=xi.tolist())
    json.dump(v, open(f"{C_DIR}/controls/{v['name']}.json", 'w'), indent=1)


def load_bank():
    return torch.cat([torch.load(f'{C_DIR}/bank_part{h}.pt') for h in (0, 1)]).to(DEV)


def rollout(net, x, y, w, C, xi, grad):
    dt = torch.softmax(w, 0)
    t_prev = torch.cat([torch.zeros(1, device=w.device), torch.cumsum(dt, 0)[:-1]])
    t_eval = (t_prev + xi).clamp(0.0, 1.0)
    vs = []
    for i in range(len(dt)):
        vs.append(checkpoint(fc.velocity, net, x, t_eval[i], y, use_reentrant=False) if grad else fc.velocity(net, x, t_eval[i], y))
        wts = torch.cat([C[i, :i], (1.0 - C[i, :i].sum()).view(1)])
        x = x + dt[i] * sum(wts[j] * vs[j] for j in range(i + 1))
    return x


@torch.no_grad()
def sample(net, noise, y, w, C, xi, batch):
    return torch.cat([rollout(net, noise[i:i + batch].to(DEV), y[i:i + batch].to(DEV), w, C, xi, False).cpu() for i in range(0, len(noise), batch)])


def objective(kind, z, ref, vae, dino, bank, grad, rbf_st=None):
    if kind == 'mse':
        return (z - ref).pow(2).mean()
    f = feats_grad(vae, dino, z) if grad else feats_nograd(vae, dino, z)
    return rbf_mmd2(f, rbf_st) if kind == 'mmd_rbf' else mmd2(f, bank)


def main(args: Args):
    torch.manual_seed(args.seed)
    net = fc.load_model()
    vae, dino, bank = load_vae(), load_dino(), load_bank()
    rbf_st = rbf_state(bank) if args.objective == 'mmd_rbf' else None
    cal = torch.load(f'{C_DIR}/refs_calib.pt')['calib']
    val = torch.load(f'{C_DIR}/refs_val.pt')['val']
    M = mask('ours3', args.n)
    w = torch.full((args.n,), float(np.log(1.0 / args.n)), device=DEV, requires_grad=True)
    Cf = torch.zeros(args.n, args.n, device=DEV, requires_grad=True)
    xi = torch.zeros(args.n, device=DEV, requires_grad=args.xi)
    groups = [{'params': [w], 'lr': args.lr_h}, {'params': [Cf], 'lr': args.lr_c}] + ([{'params': [xi], 'lr': args.lr_xi}] if args.xi else [])
    opt = torch.optim.Adam(groups)
    noise, y, ref = cal['noise'].to(DEV), cal['y'].to(DEV), cal['ref'].to(DEV)
    vn, vy, vr = val['noise'][:args.n_val].to(DEV), val['y'][:args.n_val].to(DEV), val['ref'][:args.n_val].to(DEV)

    def val_score(wd, Cd, xd):
        z = sample(net, vn, vy, wd, Cd, xd, args.batch).to(DEV)
        return float(objective(args.objective, z, vr, vae, dino, bank, False, rbf_st))

    t_init = time.time()
    norm = max(val_score(w.detach(), (Cf * M).detach(), xi.detach()), 1e-8)
    print(f'{args.name} init val {args.objective}={norm:.6f} ({time.time() - t_init:.0f}s)', flush=True)
    gen = torch.Generator().manual_seed(args.seed)
    best, t0, it, log = (1.0, w.detach().clone(), (Cf * M).detach().clone(), xi.detach().clone()), time.time(), 0, []
    snaps, snap_store, ema = {int(x) for x in args.snap_iters.split(',') if x}, {}, None
    while True:
        ti = time.time()
        idx = torch.randperm(len(noise), generator=gen)[:args.mb].to(DEV)
        opt.zero_grad(set_to_none=True)
        z = rollout(net, noise[idx], y[idx], w, Cf * M, xi, True)
        loss = objective(args.objective, z, ref[idx], vae, dino, bank, True, rbf_st) / norm
        loss.backward()
        opt.step()
        if args.variants:
            cur = [w.detach(), (Cf * M).detach(), xi.detach()]
            ema = [c.clone() for c in cur] if it == 0 else [args.ema_decay * e + (1 - args.ema_decay) * c for e, c in zip(ema, cur)]
            if it + 1 in snaps:
                snap_store[it + 1] = [c.clone() for c in cur]
        it += 1
        it_s = time.time() - ti
        done = time.time() - t0 > args.budget_s
        if it % args.val_every == 0 or done:
            wd, Cd, xd = w.detach().clone(), (Cf * M).detach().clone(), xi.detach().clone()
            score = val_score(wd, Cd, xd) / norm
            log.append((it, float(loss), score))
            print(f'{args.name} it={it} loss={float(loss):.4f} val_rel={score:.4f} it_s={it_s:.2f} {time.time() - t0:.0f}s', flush=True)
            if score < best[0]:
                best = (score, wd, Cd, xd)
        if done:
            break
    _, wd, Cd, xd = best
    test = torch.load(f'{C_DIR}/refs_test.pt')['test']
    t_test = time.time()
    z = sample(net, test['noise'], test['y'], wd, Cd, xd, args.batch)
    with torch.no_grad():
        test_mmd = float(mmd2(feats_nograd(vae, dino, z.to(DEV)), bank))
    res = dict(name=args.name, family='ours3', n=args.n, init='euler', objective=args.objective, bank='teacher', xi_on=args.xi, seed=args.seed, mb=args.mb,
               budget_s=args.budget_s, iters=it, val_init=norm, val_best_rel=best[0], n_params=int(args.n + M.sum().item() + (args.n if args.xi else 0)),
               dt=torch.softmax(wd, 0).tolist(), C=Cd.tolist(), xi=xd.tolist(), test_mse=float((z - test['ref']).pow(2).mean()), test_mmd={'teacher': test_mmd}, log=log)
    json.dump(res, open(f'{C_DIR}/controls/{args.name}.json', 'w'), indent=1)
    if args.variants:
        write_variant(res, 'final', w.detach(), (Cf * M).detach(), xi.detach())
        write_variant(res, 'ema', *ema)
        for k, c in snap_store.items():
            write_variant(res, f'it{k}', *c)
    print(args.name, 'test_mse', round(res['test_mse'], 5), 'test_mmd', round(test_mmd, 5), 'dt', np.round(res['dt'], 3), 'xi', np.round(res['xi'], 3),
          f'test {time.time() - t_test:.0f}s', flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
