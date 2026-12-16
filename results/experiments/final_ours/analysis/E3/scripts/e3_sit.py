"""E3 SiT-XL/2 (cfg 1.375 all-channel): per-sample latent L2 to the Euler-250 reference on 10k held-out noises/classes (make_pairs(31, 10000, balanced)). CLI: ref --shard i --nshards k | methods --n N."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

R = '.'
for d in ('sit_xl2/final_ours/scripts', 'sit_xl2/bench/scripts'):
    sys.path.insert(0, f'{R}/{d}')
import final_flow as ff  # noqa: E402
import gen_arm as ga  # noqa: E402

E3 = Path(R) / 'final_ours' / 'analysis' / 'E3'
SEEDS, CFG, BATCH = (123, 124, 125), 1.375, 125
CTL = Path(R) / 'final_ours' / 'sit' / 'controls'
TC = Path(R) / 'final_ours' / 'sit' / 'termcost' / 'controls'
FID_ALL = json.load(open(f'{R}/sit_xl2/adm_eval/scores_adm_all.json'))
FID_OURS = json.load(open(f'{R}/final_ours/sit/results_50k.json'))
FD = json.load(open(f'{R}/final_ours/sit/results_50k_dino.json'))


@torch.no_grad()
def euler250(net, z, y, n=250):
    x = z
    for i in range(n):
        x = x + ga.guided(net, x, i / n, y, CFG, True) / n
    return x


@torch.no_grad()
def run_arm(net, z, y, arm):
    spec = ga.arm_spec(arm)
    if isinstance(spec[0], str):
        return ga.run_solver(net, z, y, spec[0], spec[1], CFG, True)
    return ga.multistep(net, z, y, *spec, CFG, True)


def methods(n):
    out = []
    for s in SEEDS:
        p = json.load(open(CTL / f'B_N{n}_s{s}_ema.json'))
        a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device='cuda') for k in ('a', 'B', 'tau'))
        k = f'B_N{n}_s{s}_ema'
        out.append((k, 'ours', lambda net, z, y, a=a, B=B, tau=tau: ff.tab_rollout(ff.sc.velocity, net, z, y, a, B, tau), dict(fid=FID_OURS[k]['fid'], fd_dinov2=FD[k]['fd_dinov2'])))
    for label, arm in (('DSS_inclass', f'ctl_dssgrid_sit_N{n}'), ('DPMpp2M', f'dpmpp2m_N{n}'), ('UniPC3', f'unipc3_N{n}'), ('AB3', f'ab3_N{n}')):
        fid = FID_ALL.get(f'{arm}_cfg{CFG:g}ch4', {}).get('fid')
        fd = FD.get(arm, {}).get('fd_dinov2')
        out.append((f'{label}_N{n}', 'baseline', lambda net, z, y, arm=arm: run_arm(net, z, y, arm), dict(fid=fid, fd_dinov2=fd)))
    for arm in ('msefree', 'msefix'):
        for s in SEEDS:
            f = TC / f'B{arm}_N{n}_s{s}_ema.json'
            if f.exists():
                p = json.load(open(f))
                a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device='cuda') for k in ('a', 'B', 'tau'))
                out.append((f'tc_{arm}_N{n}_s{s}_ema', 'termcost', lambda net, z, y, a=a, B=B, tau=tau: ff.tab_rollout(ff.sc.velocity, net, z, y, a, B, tau), dict(fid=None, fd_dinov2=None)))
            else:
                print('pending (no control):', f, flush=True)
    return out


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['ref', 'methods'])
    pa.add_argument('--shard', type=int, default=0)
    pa.add_argument('--nshards', type=int, default=4)
    pa.add_argument('--n', type=int)
    a = pa.parse_args()
    noise, y = ff.sc.make_pairs(31, 10000, balanced=True)
    net = ff.sc.load_model()
    cache = E3 / 'cache'
    cache.mkdir(exist_ok=True)
    if a.cmd == 'ref':
        per = 10000 // a.nshards
        sl = slice(a.shard * per, (a.shard + 1) * per)
        ref = torch.cat([euler250(net, noise[sl][i:i + BATCH].to('cuda'), y[sl][i:i + BATCH].to('cuda')).cpu() for i in range(0, per, BATCH)])
        torch.save(dict(ref=ref, teacher='Euler 250, cfg 1.375 all-channel, make_pairs(31, 10000, balanced)'), cache / f'sit_ref_shard{a.shard}of{a.nshards}.pt')
        print('ref done', a.shard, flush=True)
        return
    ref = torch.cat([torch.load(cache / f'sit_ref_shard{i}of{a.nshards}.pt')['ref'] for i in range(a.nshards)])
    res = {}
    for name, kind, fn, quality in methods(a.n):
        lat = torch.cat([fn(net, noise[i:i + BATCH].to('cuda'), y[i:i + BATCH].to('cuda')).float().cpu() for i in range(0, 10000, BATCH)])
        d = (lat - ref).flatten(1).norm(dim=1)
        np.save(cache / f'sit_l2_{name}.npy', d.numpy())
        res[name] = dict(kind=kind, n=a.n, l2_mean=float(d.mean()), l2_median=float(d.median()), l2_std=float(d.std()), **quality)
        print(name, res[name], flush=True)
        json.dump(res, open(E3 / f'sit_N{a.n}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
