"""E3 EDM2-S guid-fid: per-sample latent L2 to the Heun-32 (63 NFE) reference on 10k held-out noises/classes (seeds 6000000-6009999). CLI: ref --shard i --nshards k | methods --n N."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

R = Path('.')
E3 = R / 'final_ours' / 'analysis' / 'E3'
sys.path.insert(0, str(R / 'edm2_img512' / 'structure' / 'scripts'))
import structure as st  # noqa: E402
import gas_edm2 as ge  # noqa: E402
import solvers_edm2 as se  # noqa: E402

ec, gi = st.ec, st.oc.gi
SEED0, NTOT, SEEDS = 6000000, 10000, (123, 124, 125)
CTL = R / 'final_ours' / 'edm2' / 'controls'
TC = R / 'final_ours' / 'edm2' / 'termcost' / 'controls'


def seeds_of(shard, nshards):
    per = NTOT // nshards
    return list(range(SEED0 + shard * per, SEED0 + (shard + 1) * per))


def tab_hook(path):
    p = json.load(open(path))
    a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device='cuda') for k in ('a', 'B', 'tau'))
    return lambda net, noise, labels, gnet, guidance, randn_like: st.tab_rollout(net, gnet, guidance, noise, labels, a, B, tau)


def last_row(path, method, nfe=None):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if r.get('method') == method and r.get('n') == 50000 and (nfe is None or r.get('nfe') == nfe)]
    return dict(fid=rows[-1]['fid'], fd_dinov2=rows[-1]['fd_dinov2']) if rows else dict(fid=None, fd_dinov2=None)


def methods(n, ctx):
    ours_res, base_res = R / 'final_ours' / 'edm2' / 'results.jsonl', R / 'edm2_img512' / 'results.jsonl'
    out = []
    for s in SEEDS:
        out.append((f'ours_finB_N{n}_s{s}_ema', 'ours', tab_hook(CTL / f'finB_N{n}_s{s}_ema.json'), last_row(ours_res, f'ours_finB_N{n}_s{s}_ema_50k')))
    gs = ge.load_student(ctx, f'gas_A_N{n}')
    out.append((f'GAS_A_N{n}', 'baseline', ge.student_hook(gs), last_row(base_res, f'gas_A_N{n}')))
    out.append((f'iPNDM_poly7_N{n}', 'baseline', se.make_hook('ipndm_poly7', n), last_row(base_res, 'ipndm_poly7', n)))
    out.append((f'DPMpp3M_poly7_N{n}', 'baseline', se.make_hook('dpmpp3m_poly7', n), last_row(base_res, 'dpmpp3m_poly7', n)))
    for arm in ('msefree', 'msefix'):
        for s in SEEDS:
            f = TC / f'tc_{arm}_N{n}_s{s}_ema.json'
            if f.exists():
                out.append((f'tc_{arm}_N{n}_s{s}_ema', 'termcost', tab_hook(f), last_row(ours_res, f'ours_tc_{arm}_N{n}_s{s}_ema_50k')))
            else:
                print('pending (no control):', f, flush=True)
    return out


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['ref', 'methods'])
    pa.add_argument('--shard', type=int, default=0)
    pa.add_argument('--nshards', type=int, default=2)
    pa.add_argument('--n', type=int)
    a = pa.parse_args()
    ctx = st.oc.load_ctx(dino=False)
    cache = E3 / 'cache'
    cache.mkdir(exist_ok=True)
    if a.cmd == 'ref':
        seeds = seeds_of(a.shard, a.nshards)
        lat = torch.cat([ec.sample(gi.edm_sampler, ctx['net'], ctx['gnet'], seeds[i:i + 64], ctx['w'], num_steps=32)[0].float().cpu() for i in range(0, len(seeds), 64)])
        torch.save(dict(seeds=seeds, ref=lat, teacher='EDM2 Heun 32 steps (63 NFE), edm_sampler'), cache / f'edm2_ref_shard{a.shard}of{a.nshards}.pt')
        print('ref done', a.shard, flush=True)
        return
    ref = torch.cat([torch.load(cache / f'edm2_ref_shard{i}of{a.nshards}.pt')['ref'] for i in range(a.nshards)])
    seeds = list(range(SEED0, SEED0 + NTOT))
    res = {}
    for name, kind, hook, quality in methods(a.n, ctx):
        lat = torch.cat([ec.sample(hook, ctx['net'], ctx['gnet'], seeds[i:i + 32], ctx['w'])[0].float().cpu() for i in range(0, NTOT, 32)])
        d = (lat - ref).flatten(1).norm(dim=1)
        np.save(E3 / 'cache' / f'edm2_l2_{name}.npy', d.numpy())
        res[name] = dict(kind=kind, n=a.n, l2_mean=float(d.mean()), l2_median=float(d.median()), l2_std=float(d.std()), **quality)
        print(name, res[name], flush=True)
        json.dump(res, open(E3 / f'edm2_N{a.n}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
