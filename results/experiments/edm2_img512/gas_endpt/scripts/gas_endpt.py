"""GAS students (gas_A_N{n}) with the free endpoint: (a) last sigma replaced, (b) log-sigma schedule affinely rescaled (sigma_max 80 fixed, end = sigma_M). Output = solver state at sigma_M."""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

X = Path('/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm2_img512')
sys.path.insert(0, str(X / 'scripts'))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import gas_edm2 as g  # noqa: E402
import edm2_common as ec  # noqa: E402
import oc_edm2 as oc  # noqa: E402
import solvers_edm2 as se  # noqa: E402

CTRL = X.parent / 'final_ours' / 'edm2' / 'controls'
FEATS = X / 'feats'


def endpoint(n):
    vals = [json.load(open(CTRL / f'finB_N{n}_s{s}_ema.json'))['a'][-1] for s in (123, 124, 125)]
    return sum(vals) / 3, vals


def steps_for(gs, mode, sigma_m):
    m = gs.model
    t = gs.get_t_steps().detach().double()
    sig = m.sigma(t)
    ls = torch.log(sig)
    if mode == 'a':
        ls = torch.cat([ls[:-1], ls.new_tensor([float(np.log(sigma_m))])])
    else:
        u = (ls - ls[-1]) / (ls[0] - ls[-1])
        ls = float(np.log(sigma_m)) + u * (ls[0] - float(np.log(sigma_m)))
    big_l = torch.log1p(torch.exp(2 * ls))
    bd, bm = m.vp_beta_d, m.vp_beta_min
    t_new = (-bm + torch.sqrt(bm ** 2 + 2 * bd * big_l)) / bd
    return t_new.to(t.dtype).float().to(gs.mu_logit.device), sig, torch.exp(ls)


def variant(ctx, n, mode, sigma_m=None):
    gs = g.load_student(ctx, f'gas_A_N{n}')
    if sigma_m is None:
        sigma_m = endpoint(n)[0]
    t_new, _, _ = steps_for(gs, mode, sigma_m)
    gs.solver.get_time_steps = lambda **kw: t_new
    s_end = gs.model.s(t_new[-1]).item()

    def hook(net, noise, labels, gnet, guidance, randn_like):
        return gs.student_sampler_fn(noise, condition=labels)[0] / s_end
    return gs, hook, t_new


def check(n=4):
    ctx = oc.load_ctx(dino=False)
    gs = g.load_student(ctx, f'gas_A_N{n}')
    base = g.student_hook(gs)
    own_end = float(gs.model.sigma(gs.get_t_steps().detach())[-1])
    z0, _ = ec.sample(base, ctx['net'], ctx['gnet'], list(range(16)), ctx['w'])
    out = {'N': n, 'own_end_sigma': own_end}
    for mode in ('a', 'b'):
        _, hook, t_new = variant(ctx, n, mode, sigma_m=own_end)
        z1, _ = ec.sample(hook, ctx['net'], ctx['gnet'], list(range(16)), ctx['w'])
        out[f'rel_l2_{mode}'] = ((z1 - z0).norm() / z0.norm()).item()
    print(json.dumps(out), flush=True)


def run_shard(n, mode, shard, nshards=5, num_images=50000, batch=64):
    name = f'gas_A_N{n}_endpt_{mode}'
    per = num_images // nshards
    seeds = list(range(shard * per, (shard + 1) * per))
    out = FEATS / f'{name}_shard{shard}.npz'
    if out.exists():
        return
    t0 = time.time()
    ctx = oc.load_ctx(dino=False)
    gs, hook, t_new = variant(ctx, n, mode)
    print(name, 'sigmas', gs.model.sigma(t_new).tolist(), flush=True)
    stats = ec.StreamStats()
    for i in range(0, len(seeds), batch):
        lat, _ = ec.sample(hook, ctx['net'], ctx['gnet'], seeds[i:i + batch], ctx['w'])
        stats.update(ec.decode(ctx['encoder'], lat))
        if (i // batch) % 20 == 0:
            print(f'{name} shard {shard}: {stats.n}/{len(seeds)} {time.time() - t0:.0f}s', flush=True)
    stats.save(str(out) + '.tmp.npz')
    os.replace(str(out) + '.tmp.npz', out)
    feats = [FEATS / f'{name}_shard{i}.npz' for i in range(nshards)]
    if not all(f.exists() for f in feats):
        return
    try:
        os.mkdir(FEATS / f'{name}_merge.lock')
    except FileExistsError:
        return
    merge(n, mode, name, feats, np.asarray(gs.model.sigma(t_new).tolist()))


def merge(n, mode, name, feats, sig):
    base = [json.loads(l) for l in open(X / 'results.jsonl') if json.loads(l).get('method') == f'gas_A_N{n}'][0]
    stats = ec.merge_shards(feats)
    res = ec.metrics(stats)
    em, vals = endpoint(n)
    row = dict(method=name, nfe=n, fid=float(res['fid']), fd_dinov2=float(res['fd_dinov2']), n=stats['num_images'], seeds='0-%d' % (stats['num_images'] - 1),
               schedule=f'gas_A_N{n} learned schedule/coefs unchanged; sigmas {np.round(sig, 5).tolist()}', source='GAS student gas_A + free endpoint (no retraining)',
               preset=se.PRESET, endpoint_sigma=em, endpoint_seeds=vals,
               notes=('(a) endpoint-only: last sigma replaced by mean endpoint' if mode == 'a' else '(b) log-sigma schedule affinely rescaled, sigma_max=80 fixed, end=mean endpoint')
               + f'; output = state at sigma_M (VP state / s), no final denoise; endpoint = mean a[-1] of finB_N{n}_s123/124/125_ema; base gas_A_N{n} fid {base["fid"]:.3f}',
               code='gas_endpt/scripts/gas_endpt.py')
    with open(X / 'results.jsonl', 'a') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)
    shards = [np.load(f) for f in feats]
    np.savez(FEATS / f'{name}_merged.npz', **{k: sum(s[k] for s in shards) for k in shards[0].files})
    for f in feats:
        os.remove(f)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['check', 'shard', 'endpoints', 'merge'])
    p.add_argument('--n', type=int, default=4)
    p.add_argument('--mode', default='a')
    p.add_argument('--shards', default='0')
    a = p.parse_args()
    if a.cmd == 'check':
        check(a.n)
    elif a.cmd == 'merge':
        ctx = oc.load_ctx(dino=False)
        for n in (3, 4, 5, 6):
            for mode in ('a', 'b'):
                name = f'gas_A_N{n}_endpt_{mode}'
                feats = [FEATS / f'{name}_shard{i}.npz' for i in range(5)]
                if all(f.exists() for f in feats):
                    gs, _, t_new = variant(ctx, n, mode)
                    merge(n, mode, name, feats, np.asarray(gs.model.sigma(t_new).tolist()))
    elif a.cmd == 'endpoints':
        for n in (3, 4, 5, 6):
            print(n, endpoint(n))
    else:
        for s in a.shards.split(','):
            run_shard(a.n, a.mode, int(s))
