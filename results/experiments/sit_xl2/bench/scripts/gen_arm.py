"""Common evaluation pipeline: one 10k shard of the 50k balanced set (noise seed 20) through one solver arm; saves Inception pool + logit features.

NFE = network evaluations of the guided velocity (one CFG forward pair = 1 NFE). The N in an arm name is the NFE: heun_N/midpoint_N use N/2 steps (even N only),
all other arms use N steps with 1 NFE per step. All fixed-schedule arms use uniform timesteps t_i = i/N (as euler_N).
Arms: heun_N, midpoint_N, ab3_N, ab4_N (lower-order warm-up), ipndm_N (identical to ab4_N on a uniform grid), dpmpp2m_N (DPM-Solver++(2M), data prediction
x0 = x + (1-t) v, alpha=t, sigma=1-t; the singular t=0 step is a first Euler step, the last step to t=1 is first order), unipc3_N (any guidance),
vab2_on_<ctl>/vab3_on_<ctl> (variable-step Adams-Bashforth on the timesteps of controls/<ctl>.json),
dpmpp2m_lsnr_N<n> (same update on a logSNR-uniform grid: lambda uniform in [log(e/(1-e)), log((1-e)/e)], e=1e-3, t_0=0 and t_n=1 as in dpmpp2m_N).
unipc3_N uses make_scheduler('unipc3'): diffusers UniPC with flow sigmas, flow_shift 1.0, i.e. a uniform-t grid (not logSNR-uniform).
"""
import json
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, 'sit_xl2/protocol_audit/scripts')
sys.path.insert(0, 'sit_xl2/adm_eval/scripts')

import numpy as np
import torch
import tyro

from audit_common import inception_feats
from sit_common import DEV, NULL, ROOT, decode, load_model, load_vae, make_pairs
from sota_common import make_scheduler

OUT = f'{ROOT}/bench'
DINO_OUT = 'final_ours/sit/feats_dino'


@dataclass
class Args:
    arm: str = 'dss10'
    cfg: float = 1.5
    shard: int = 0
    batch: int = 125
    cfg_all_channels: bool = False
    adm: bool = False
    dino: bool = False
    pop_seed: int = 20


def guided(net, x, t, y, cfg, all_channels=False):
    b = x.shape[0]
    if cfg == 1.0 and all_channels:
        return net.forward(x, torch.full((b,), float(t), device=x.device), y)
    t = torch.full((2 * b,), float(t), device=x.device)
    xx, yy = torch.cat([x, x]), torch.cat([y, torch.full_like(y, NULL)])
    if not all_channels:
        return net.forward_with_cfg(xx, t, yy, cfg)[:b]
    cond, uncond = net.forward(xx, t, yy).chunk(2)
    return uncond + cfg * (cond - uncond)


def adams_matrix(c=None, d=None, n=None):
    """Strictly lower-triangular history weights C (DSS convention: row i weight on v_j, j < i; diagonal = 1 - row sum)."""
    C = np.zeros((n, n))
    for i in range(n):
        if c is not None and i >= 1:
            C[i, i - 1] = -c[i]
        if d is not None and i >= 2:
            C[i, i - 2] = -d[i]
    return C


AB_COEFS = {1: [1.0], 2: [-1 / 2, 3 / 2], 3: [5 / 12, -16 / 12, 23 / 12], 4: [-9 / 24, 37 / 24, -59 / 24, 55 / 24]}


def fixed_ab_matrix(order, n):
    """Constant-step Adams-Bashforth of the given order with lower-order warm-up; coefficients oldest..newest, as C rows."""
    C = np.zeros((n, n))
    for i in range(n):
        co = AB_COEFS[min(order, i + 1)]
        for k in range(len(co) - 1):
            C[i, i - (len(co) - 1) + k] = co[k]
    return C


def variable_ab_matrix(dt, order):
    """Variable-step Adams-Bashforth: weights on v_j are the integrals of the Lagrange basis through past nodes over the current step, divided by dt_i."""
    n = len(dt)
    ts = np.concatenate([[0.0], np.cumsum(dt)])
    C = np.zeros((n, n))
    for i in range(n):
        idx = list(range(max(0, i + 1 - order), i + 1))
        for j in idx[:-1]:
            p = np.poly1d([1.0])
            for m in idx:
                if m != j:
                    p = p * np.poly1d([1.0, -ts[m]]) / (ts[j] - ts[m])
            P = p.integ()
            C[i, j] = (P(ts[i + 1]) - P(ts[i])) / dt[i]
    return C


def arm_spec(arm):
    """Returns (dt, C) for multistep arms or ('unipc3', n)."""
    if arm.startswith(('euler_N', 'ab2_N')):
        n = int(arm.split('N')[1])
        return np.full(n, 1.0 / n), adams_matrix(c=np.full(n, 0.5 if arm.startswith('ab2') else 0.0), n=n)
    if arm.startswith(('ab3_N', 'ab4_N', 'ipndm_N')):
        n = int(arm.split('N')[1])
        return np.full(n, 1.0 / n), fixed_ab_matrix(4 if arm.startswith(('ab4', 'ipndm')) else 3, n)
    if arm.startswith(('vab2_on_', 'vab3_on_')):
        dt = np.array(json.load(open(f'{ROOT}/controlled/controls/{arm.split("_on_")[1]}.json'))['dt'])
        return dt, variable_ab_matrix(dt, int(arm[3]))
    if arm.startswith(('heun_N', 'midpoint_N')):
        n = int(arm.split('N')[1])
        assert n % 2 == 0, 'two-stage arms need even NFE'
        return arm.split('_')[0], n
    if arm.startswith('ctl_'):
        p = json.load(open(f'{ROOT}/controlled/controls/{arm[4:]}.json'))
        return np.array(p['dt']), np.array(p['C'])
    if arm.startswith('dss'):
        p = json.load(open(f'{ROOT}/dss/dss_sit_params.json'))['solvers'][arm[3:]]
        dt = np.array(p['dt'])
        return dt / dt.sum(), np.array(p['C'])
    if arm.startswith('dpmpp2m_lsnr_N'):
        return 'dpmpp2m_lsnr', int(arm.split('N')[1])
    if arm.startswith(('unipc3_N', 'dpmpp2m_N')):
        return arm.split('_')[0], int(arm.split('N')[1])
    if arm.startswith('ours2_N'):
        r = json.load(open(f'{ROOT}/summary.json'))['results'][f'optimal_N{arm.split("N")[1]}']
        return np.array(r['h']), adams_matrix(c=r['c'], n=len(r['h']))
    if arm == 'ours2lam10_N5':
        r = json.load(open(f'{ROOT}/distribution/results/lam10.json'))
        return np.array(r['h']), adams_matrix(c=r['c'], n=len(r['h']))
    if arm.startswith('ours3_N') or arm == 'ours3lam10_N5':
        f = 'lambda10_N5' if 'lam10' in arm else f'fidelity_N{arm.split("N")[1]}'
        r = json.load(open(f'{ROOT}/three_weight/results/{f}.json'))
        return np.array(r['h']), adams_matrix(c=r['c'], d=r['d'], n=len(r['h']))
    raise ValueError(arm)


@torch.no_grad()
def multistep(net, x, y, dt, C, cfg, all_channels=False):
    t, vs = 0.0, []
    for i in range(len(dt)):
        vs.append(guided(net, x, t, y, cfg, all_channels))
        w = list(C[i, :i]) + [1.0 - C[i, :i].sum()]
        x = x + float(dt[i]) * sum(float(wj) * vj for wj, vj in zip(w, vs))
        t += float(dt[i])
    return x


@torch.no_grad()
def two_stage(net, x, y, kind, nfe, cfg, all_channels=False):
    n, t = nfe // 2, 0.0
    h = 1.0 / n
    for _ in range(n):
        v1 = guided(net, x, t, y, cfg, all_channels)
        if kind == 'heun':
            v2 = guided(net, x + h * v1, t + h, y, cfg, all_channels)
            x = x + h * 0.5 * (v1 + v2)
        else:
            x = x + h * guided(net, x + 0.5 * h * v1, t + 0.5 * h, y, cfg, all_channels)
        t += h
    return x


def lsnr_grid(n, eps=1e-3):
    lam = np.linspace(np.log(eps / (1 - eps)), np.log((1 - eps) / eps), n + 1)
    ts = 1 / (1 + np.exp(-lam))
    ts[0], ts[n] = 0.0, 1.0
    return ts


@torch.no_grad()
def dpmpp2m(net, x, y, n, cfg, all_channels=False, lsnr=False):
    ts = lsnr_grid(n) if lsnr else np.arange(n + 1) / n
    lam = np.full(n + 1, np.nan)
    lam[1:n] = np.log(ts[1:n] / (1 - ts[1:n]))
    d_prev = None
    for i in range(n):
        v = guided(net, x, ts[i], y, cfg, all_channels)
        d = x + (1 - ts[i]) * v
        if i == 0:
            x = x + (ts[1] - ts[0]) * v
        elif i == n - 1:
            x = d
        else:
            h = lam[i + 1] - lam[i]
            dd = d if i == 1 else d + 0.5 * h / (lam[i] - lam[i - 1]) * (d - d_prev)
            x = ((1 - ts[i + 1]) / (1 - ts[i])) * x - ts[i + 1] * float(np.expm1(-h)) * dd
        d_prev = d
    return x


@torch.no_grad()
def unipc3(net, x, y, n, cfg, all_channels=False):
    sched = make_scheduler('unipc3', n)
    for i, ts in enumerate(sched.timesteps):
        x = sched.step(-guided(net, x, 1.0 - float(sched.sigmas[i]), y, cfg, all_channels), ts, x).prev_sample
    return x


def run_solver(net, x, y, kind, n, cfg, all_channels):
    if kind in ('heun', 'midpoint'):
        return two_stage(net, x, y, kind, n, cfg, all_channels)
    if kind == 'dpmpp2m_lsnr':
        return dpmpp2m(net, x, y, n, cfg, all_channels, lsnr=True)
    return (dpmpp2m if kind == 'dpmpp2m' else unipc3)(net, x, y, n, cfg, all_channels)


def main(args: Args):
    noise, y = make_pairs(args.pop_seed, 50000, balanced=True)
    pop = '' if args.pop_seed == 20 else f'_pop{args.pop_seed}'
    sl = slice(10000 * args.shard, 10000 * (args.shard + 1))
    noise, y = noise[sl], y[sl]
    net = load_model()
    spec = arm_spec(args.arm)
    if isinstance(spec[0], str):
        kind, n = spec
        z = torch.cat([run_solver(net, noise[i:i + args.batch].to(DEV), y[i:i + args.batch].to(DEV), kind, n, args.cfg, args.cfg_all_channels).cpu()
                       for i in range(0, len(noise), args.batch)])
    else:
        z = torch.cat([multistep(net, noise[i:i + args.batch].to(DEV), y[i:i + args.batch].to(DEV), *spec, args.cfg, args.cfg_all_channels).cpu()
                       for i in range(0, len(noise), args.batch)])
    imgs = decode(load_vae(), z)
    if args.dino:
        import dino_common as dc  # EDM2 detector, only with --dino
        acc = dc.Accumulator()
        acc.update(imgs)
        os.makedirs(f'{DINO_OUT}', exist_ok=True)
        acc.save(f'{DINO_OUT}/{args.arm}_shard{args.shard}.npz')
        print('done dino', args.arm, args.shard, flush=True)
        return
    pool, logits = inception_feats(imgs)
    np.savez(f'{OUT}/feats/{args.arm}_cfg{args.cfg:g}{"ch4" if args.cfg_all_channels else ""}{pop}_shard{args.shard}.npz', pool=pool, logits=logits)
    if args.adm:
        from adm_common import adm_activations, make_evaluator  # TF is imported only when --adm is set, so default runs are unchanged
        adm_pool, adm_spatial, adm_probs = adm_activations(make_evaluator(), imgs.permute(0, 2, 3, 1).numpy())
        np.savez(f'{OUT}/feats_adm/{args.arm}_cfg{args.cfg:g}{"ch4" if args.cfg_all_channels else ""}{pop}_shard{args.shard}.npz', pool=adm_pool, spatial=adm_spatial, probs=adm_probs)
    print('done', args.arm, args.cfg, args.shard, flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
