"""Terminal-objective study on the Adams-form solver (same pipeline as design.py, generalised).
Objectives: mmd_rbf (RBF-MMD, 0.5/1/2 x median bank distance) | mse | mse_mmd | mmd | traj | traj_mmd | l1 (paired latent L1) | dino (paired squared distance of DINOv2 features of decoded x_N and decoded teacher); MMD on DINOv2 features vs a teacher (exact-solver images) or real (ADM ImageNet) bank.
Init: euler | ctl:<controls name> | dss_released. Writes controls/<name>.json (dt, C, test metrics) for bench/gen_arm.py arm ctl_<name>."""
import json
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, 'sit_xl2/scripts')
sys.path.insert(0, 'sit_xl2/distribution/scripts')
sys.path.insert(0, 'sit_xl2/controlled/scripts')
sys.path.insert(0, 'edm2_img512/amogh_list/scripts')

import numpy as np
import torch
import tyro

from design import mask, rollout as terminal_rollout
from rbf_cost import rbf_mmd2, rbf_state
from dist_common import N_BANK, bank_feats, dino_feats, feats_grad, feats_nograd, load_dino, mmd2
from sit_common import DEV, GUIDANCE, ROOT, adm_images, guided_path, load_model, load_vae, velocity
from torch.utils.checkpoint import checkpoint

OUT = f'{ROOT}/controlled'
END_U0 = float(np.log(1.0 - 1.0 / 1.002))


@dataclass
class Args:
    name: str = 'test'
    family: str = 'ours3'
    n: int = 5
    init: str = 'euler'
    objective: str = 'mse_mmd'
    bank: str = 'teacher'
    lam: float = 10.0
    calib: str = 'refs_calib.pt'
    val: str = 'refs_val.pt'
    seed: int = 123
    mb: int = 32
    lr_h: float = 0.05
    lr_c: float = 0.02
    budget_s: float = 1200.0
    batch: int = 128
    variants: bool = False
    ema_decay: float = 0.95
    snap_iters: str = '30'
    free_end: bool = False
    lr_end: float = 0.05


def end_time(u):
    """t_N = 1 - exp(u) < 1, u unconstrained; init u0 = log(1 - 1/1.002), the flow time of EDM sigma 0.002. None = fixed end 1."""
    return None if u is None else 1.0 - u.exp()


def clone_or_none(t):
    return None if t is None else t.detach().clone()


def write_variant(res, tag, w, C, u=None):
    """Sibling control <name>_<tag>.json with the given controls (test metrics belong to the best iterate and are dropped); dt sums to the end time t_N."""
    v = {k: x for k, x in res.items() if not k.startswith('test_') and k != 'log'}
    v.update(name=f"{res['name']}_{tag}", variant=tag, dt=(torch.softmax(w, 0) * (1.0 if u is None else end_time(u))).tolist(), t_end=1.0 if u is None else float(end_time(u)), C=C.tolist())
    json.dump(v, open(f"{OUT}/controls/{v['name']}.json", 'w'), indent=1)


@torch.no_grad()
def real_bank(dino):
    imgs = adm_images()[:N_BANK]
    return torch.cat([dino_feats(dino, torch.from_numpy(np.ascontiguousarray(imgs[i:i + 100])).permute(0, 3, 1, 2).to(DEV).float() / 255)
                      for i in range(0, N_BANK, 100)])


def rollout_states(net, x, y, w, C, grad, tend=None):
    """All states x_1..x_N and their times (differentiable in dt); tend scales the softmax step fractions to span [0, t_N]."""
    dt = torch.softmax(w, 0) if tend is None else torch.softmax(w, 0) * tend
    t = torch.cumsum(dt, 0)
    t_prev = torch.cat([torch.zeros(1, device=w.device), t[:-1]])
    vs, xs = [], []
    for i in range(len(dt)):
        vs.append(checkpoint(velocity, net, x, t_prev[i], y, use_reentrant=False) if grad else velocity(net, x, t_prev[i], y))
        wts = torch.cat([C[i, :i], (1.0 - C[i, :i].sum()).view(1)])
        x = x + dt[i] * sum(wts[j] * vs[j] for j in range(i + 1))
        xs.append(x)
    return xs, t


def traj_loss(xs, t, traj):
    """Mean over steps of |x_k - X(t_k)|^2 with X linearly interpolated on the 101-point dopri5 grid."""
    total = 0.0
    for k, x in enumerate(xs):
        pos = (t[k] * 100.0).clamp(0.0, 100.0)
        i0 = int(torch.clamp(pos.detach().floor(), 0, 99).item())
        f = pos - i0
        target = (1.0 - f) * traj[:, i0].float() + f * traj[:, i0 + 1].float()
        total = total + (x - target).pow(2).mean()
    return total / len(xs)


def init_params(args):
    if args.init == 'euler':
        return np.full(args.n, np.log(1.0 / args.n)), np.zeros((args.n, args.n))
    if args.init == 'dss_released':
        p = json.load(open(f'{ROOT}/dss/dss_sit_params.json'))['solvers'][str(args.n)]
        dt = np.array(p['dt'])
        return np.log(dt / dt.sum()), np.array(p['C'])
    p = json.load(open(f'{OUT}/controls/{args.init[4:]}.json'))
    return np.log(np.array(p['dt'])), np.array(p['C'])


def main(args: Args):
    net = load_model()
    if GUIDANCE == 'g15c3':
        val = torch.load(f'{OUT}/refs_calib.pt')['val']
    else:
        val = torch.load(guided_path(f'{OUT}/{args.val}'))['val']
    cal = torch.load(guided_path(f'{OUT}/{args.calib}'))['calib']
    M = mask(args.family, args.n)
    w0, C0 = init_params(args)
    w = torch.tensor(w0, dtype=torch.float32, device=DEV).requires_grad_(True)
    Cf = torch.tensor(C0, dtype=torch.float32, device=DEV).requires_grad_(True)
    groups = [{'params': [w], 'lr': args.lr_h}, {'params': [Cf], 'lr': args.lr_c}]
    u = None
    if args.free_end:
        u = torch.tensor(END_U0, dtype=torch.float32, device=DEV).requires_grad_(True)
        groups.append({'params': [u], 'lr': args.lr_end})
    opt = torch.optim.Adam(groups)
    noise, y, ref = cal['noise'].to(DEV), cal['y'].to(DEV), cal['ref'].to(DEV)
    vae, dino = load_vae(), load_dino()
    banks = dict(teacher=bank_feats(dino), real=real_bank(dino))
    bank = banks[args.bank]
    rbf_st = rbf_state(bank) if args.objective == 'mmd_rbf' else None
    use_mmd, use_traj = 'mmd' in args.objective, args.objective.startswith('traj')
    use_mse = args.objective.startswith('mse')
    use_l1, use_dino = args.objective == 'l1', args.objective == 'dino'
    if use_traj:
        tr = torch.load(f'{OUT}/refs_traj.pt')
        traj_cal, traj_val = tr['calib'].to(DEV), tr['val'][:128].to(DEV)
    vn, vy, vr = val['noise'][:128].to(DEV), val['y'][:128].to(DEV), val['ref'][:128].to(DEV)
    calf = feats_nograd(vae, dino, ref) if use_dino else None
    valf = feats_nograd(vae, dino, vr) if use_dino else None

    def terms(xs, t, z, sl_traj, feats, rf=None):
        out = {}
        if use_l1:
            out['l1'] = (z - sl_traj[1]).abs().mean()
        if use_dino:
            out['dino'] = (feats - rf).pow(2).sum(1).mean()
        if use_mse:
            out['mse'] = (z - sl_traj[1]).pow(2).mean()
        if use_traj:
            out['traj'] = traj_loss(xs, t, sl_traj[0])
        if use_mmd:
            out['mmd'] = mmd2(feats, bank) if rbf_st is None else rbf_mmd2(feats, rbf_st)
        return out

    def val_terms(wd, Cd, ud=None):
        with torch.no_grad():
            xs, t = rollout_states(net, vn, vy, wd, Cd, False, end_time(ud))
            return {k: float(v) for k, v in terms(xs, t, xs[-1], (traj_val if use_traj else None, vr), feats_nograd(vae, dino, xs[-1]) if use_mmd or use_dino else None, valf).items()}

    norm = {k: max(abs(v), 1e-8) for k, v in val_terms(w.detach(), (Cf * M).detach(), clone_or_none(u)).items()}

    def combine(tm):
        return sum((args.lam if k == 'mmd' and len(tm) > 1 else 1.0) * v / norm[k] for k, v in tm.items())

    gen = torch.Generator().manual_seed(args.seed)
    best, best_u, t0, it, log = (float('inf'), None, None), None, time.time(), 0, []
    snaps, snap_store, ema = {int(x) for x in args.snap_iters.split(',') if x}, {}, None
    while True:
        idx = torch.randperm(len(noise), generator=gen)[:args.mb].to(DEV)
        opt.zero_grad(set_to_none=True)
        xs, t = rollout_states(net, noise[idx], y[idx], w, Cf * M, True, end_time(u))
        tm = terms(xs, t, xs[-1], (traj_cal[idx] if use_traj else None, ref[idx]), feats_grad(vae, dino, xs[-1]) if use_mmd or use_dino else None, calf[idx] if use_dino else None)
        loss = combine(tm)
        loss.backward()
        opt.step()
        if args.variants:
            cur = [w.detach(), (Cf * M).detach()] + ([u.detach()] if u is not None else [])
            ema = [c.clone() for c in cur] if it == 0 else [args.ema_decay * e + (1 - args.ema_decay) * c for e, c in zip(ema, cur)]
            if it + 1 in snaps:
                snap_store[it + 1] = [c.clone() for c in cur]
        it += 1
        done = time.time() - t0 > args.budget_s
        if it % 10 == 0 or done:
            wd, Cd = w.detach().clone(), (Cf * M).detach().clone()
            vt = val_terms(wd, Cd, clone_or_none(u))
            score = combine(vt)
            log.append((it, float(loss), vt))
            print(f'{args.name} it={it} loss={float(loss):.4f} val={score:.4f} {vt} {time.time() - t0:.0f}s', flush=True)
            if score < best[0]:
                best = (score, wd, Cd)
                best_u = clone_or_none(u)
        if done:
            break
    _, wd, Cd = best
    test = torch.load(guided_path(f'{ROOT}/refs_test.pt') if GUIDANCE != 'g15c3' else f'{ROOT}/refs.pt')['test']
    z = torch.cat([terminal_rollout(net, test['noise'][i:i + args.batch].to(DEV), test['y'][i:i + args.batch].to(DEV), wd, Cd, False).cpu() if best_u is None else rollout_states(net, test['noise'][i:i + args.batch].to(DEV), test['y'][i:i + args.batch].to(DEV), wd, Cd, False, end_time(best_u))[0][-1].cpu()
                   for i in range(0, len(test['noise']), args.batch)])
    with torch.no_grad():
        f = feats_nograd(vae, dino, z.to(DEV))
        test_mmd = {k: float(mmd2(f, b)) for k, b in banks.items()}
        extra = dict(test_l1=float((z - test['ref']).abs().mean()), test_dino=float((f.cpu() - feats_nograd(vae, dino, test['ref'].to(DEV)).cpu()).pow(2).sum(1).mean())) if use_l1 or use_dino else {}
    res = dict(name=args.name, family=args.family, n=args.n, init=args.init, objective=args.objective, bank=args.bank, lam=args.lam,
               calib=args.calib, seed=args.seed, budget_s=args.budget_s, iters=it, val_best=best[0], norm=norm,
               n_params=int(args.n + M.sum().item()), dt=(torch.softmax(wd, 0) * (1.0 if best_u is None else end_time(best_u))).tolist(), t_end=1.0 if best_u is None else float(end_time(best_u)), free_end=args.free_end, C=Cd.tolist(),
               test_mse=float((z - test['ref']).pow(2).mean()), test_mmd=test_mmd, log=log, **extra)
    json.dump(res, open(f'{OUT}/controls/{args.name}.json', 'w'), indent=1)
    if args.variants:
        write_variant(res, 'final', w.detach(), (Cf * M).detach(), clone_or_none(u))
        write_variant(res, 'ema', ema[0], ema[1], ema[2] if u is not None else None)
        for k, c in snap_store.items():
            write_variant(res, f'it{k}', c[0], c[1], c[2] if u is not None else None)
    print(args.name, 'test_mse', round(res['test_mse'], 5), 'test_mmd', test_mmd, 'dt', np.round(res['dt'], 3), flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
