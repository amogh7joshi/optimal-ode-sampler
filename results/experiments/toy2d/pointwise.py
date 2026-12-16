"""Toy analogue of E3: per-sample L2 between each method's x_N and the same-noise teacher endpoint, next to its W2 to data, on the diag final-eval sets.
Teacher = Heun on the EDM rho-7 grid with 128 steps (rho_grid(128), sigma 80 -> 0.002), i.e. the same fine solver that made the paired-MSE (num) target in diag.pools.
Noise set i = torch.randn(10000, 2, Generator().manual_seed(101 + i)), as in base.py yeval and diag.final. Usage: DS=<ds> python pointwise.py"""
import json
import os
import numpy as np
import torch
import core
from core import heun, rho_grid
import diag
import eval10k

DS = core.DS
DIR = f'{DS}/diag'


def teacher(D, seed):
    with torch.no_grad():
        return heun(D, torch.randn(10000, 2, generator=torch.Generator().manual_seed(seed)), rho_grid(128)).numpy()


def main():
    Ds = diag.models()
    res = json.load(open(f'{DIR}/diag_results.json'))
    out = {}
    L = [f'# {DS}: per-sample L2 to the same-noise teacher endpoint vs W2 to data (n=10k per eval set, noise seeds 101-105, data seeds 201-205)', '',
         'Teacher endpoint = Heun, EDM rho-7 grid, 128 steps (sigma 80 -> 0.002), the same solver that produced the paired-MSE (num) training target. L2 = ||x_N - x_teacher||_2 per sample.', '']
    for name, D in Ds.items():
        T = {s: teacher(D, s) for s in eval10k.NS}
        methods = list(res[name]['per_set'])
        out[name] = {}
        L += [f'## {name}', '', '| method | L2 mean (sets 0-4) | L2 mean, avg | L2 median (sets 0-4) | L2 median, avg | W2 to data (sets 0-4) | W2 avg |', '|---|---|---|---|---|---|---|']
        for m in methods:
            ye = torch.load(f'{DS}/out/{name}_{m}.pt')['yeval']
            d = [np.linalg.norm(ye[s].numpy().astype(np.float64) - T[s], axis=1) for s in eval10k.NS]
            mean, med, w2 = [float(x.mean()) for x in d], [float(np.median(x)) for x in d], res[name]['per_set'][m]
            out[name][m] = dict(l2_mean=mean, l2_median=med, w2_data=w2)
            lab = f"{m} ({res[name]['chosen']})" if m == 'diag_best' else ('diag_num (paired-MSE)' if m == 'diag_num' else m)
            f = lambda v: ' / '.join(f'{x:.4f}' for x in v)
            L.append(f'| {lab} | {f(mean)} | {np.mean(mean):.4f} | {f(med)} | {np.mean(med):.4f} | {f(w2)} | {np.mean(w2):.4f} |')
        cb, cn = res[name]['chosen'], 'num_cur'
        vb, vn = (json.load(open(f'{DIR}/val_{name}_{c}.json')) for c in (cb, cn))
        gb, gn = diag.grid()[cb], diag.grid()[cn]
        out[name]['budget'] = dict(selected=dict(cfg=cb, iters=gb['IT'], batch=int(gb['BS']), cell_wall_s=vb['sec']), num=dict(cfg=cn, iters=gn['IT'], batch=int(gn['BS']), cell_wall_s=vn['sec']))
        L += ['', f"Budget: ours selected {cb} = {gb['IT']} iters, batch {gb['BS']}, cell wall {vb['sec']} s; paired-MSE num_cur = {gn['IT']} iters, batch {gn['BS']}, cell wall {vn['sec']} s. "
              f"Fixed iteration counts, no wall budget; walls measured with 20 cells sharing 20 CPUs. Same budget: {'yes' if (gb['IT'], gb['BS']) == (gn['IT'], gn['BS']) else 'no'}.", '']
    json.dump(out, open(f'{DIR}/pointwise.json', 'w'), indent=1)
    open(f'{DIR}/pointwise_table.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    main()
