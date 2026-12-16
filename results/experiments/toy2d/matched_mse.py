"""Matched paired-MSE arm: cost 'num' (paired MSE to the heun128 teacher endpoint, diag.pools) with the iterations and batch of each cell's selected ours, fit seeds 1/2/3 (minibatch generator; init is the deterministic DDIM tableau).
Evaluated on the diag final-eval sets (noise 101-105 vs data 201-205, n=10k): W2 to data (exact, POT) and per-sample L2 to the same-noise heun128 teacher endpoint.
Usage: DS=<ds> python matched_mse.py fit MODEL SEED | DS=<ds> python matched_mse.py report"""
import json
import os
import sys
import time
import numpy as np
import torch
import core
from core import N, Tableau, heun, rho_grid
import diag
import eval10k

DS = core.DS
DIR = f'{DS}/diag'
MM = f'{DIR}/matched_mse'
SEEDS = (1, 2, 3)


def noise(seed):
    return torch.randn(10000, 2, generator=torch.Generator().manual_seed(seed))


def evaluate(D, T):
    out = dict(w2=[], l2_mean=[], l2_median=[])
    for i, s in enumerate(eval10k.NS):
        z = noise(s)
        with torch.no_grad():
            y, t = T(D, z).numpy(), heun(D, z, rho_grid(128)).numpy()
        d = np.linalg.norm(y.astype(np.float64) - t, axis=1)
        out['w2'].append(eval10k.w2(y, eval10k.data(DS, 10000, eval10k.DSD[i])))
        out['l2_mean'].append(float(d.mean()))
        out['l2_median'].append(float(np.median(d)))
    return out


def fit(name, seed):
    res = json.load(open(f'{DIR}/diag_results.json'))
    cfg = diag.grid()[res[name]['chosen']]
    os.environ['BS'] = cfg['BS']
    os.environ['FIT_SEED'] = str(seed)
    D = diag.models()[name]
    zp, r = diag.pools(name, D)
    t0 = time.time()
    T = core.fit(D, zp, r, 'num', it=cfg['IT'], lr=0.02)
    sec = round(time.time() - t0)
    torch.save(T.state_dict(), f'{MM}/{name}_s{seed}.pt')
    out = dict(model=name, seed=seed, matched_to=res[name]['chosen'], iters=cfg['IT'], batch=int(cfg['BS']), lr=0.02, train_s=sec, a=[float(x) for x in T.a()], **evaluate(D, T))
    json.dump(out, open(f'{MM}/{name}_s{seed}.json', 'w'), indent=1)
    print(name, seed, out['w2'], flush=True)


def report():
    res = json.load(open(f'{DIR}/diag_results.json'))
    Ds = diag.models()
    f = lambda v: ' / '.join(f'{x:.4f}' for x in v)
    L = [f'# {DS}: matched paired-MSE (same iterations and batch as the selected ours cell) vs ours selected', '',
         'Eval sets i=0..4: noise 101-105 vs data 201-205, n=10k. W2 = exact W2 to data. L2 = per-sample ||x_N - x_teacher||, teacher = Heun rho-7 128 steps on the same noise (the paired-MSE target solver).',
         'Paired-MSE fit seeds 1/2/3 change only the minibatch generator (tableau init is deterministic DDIM); ours selected was fit with seed 1, so MSE s1 is the matched-seed pair.', '']
    for name, D in Ds.items():
        cb = res[name]['chosen']
        T = Tableau(rho_grid(N))
        T.load_state_dict(torch.load(f'{DIR}/{name}_{cb}.pt'))
        ours = evaluate(D, T)
        ours['w2'] = res[name]['per_set']['diag_best']
        rows = [(f'ours selected ({cb}, fit seed 1)', ours)]
        for s in SEEDS:
            p = f'{MM}/{name}_s{s}.json'
            if os.path.exists(p):
                rows.append((f'paired-MSE matched, fit seed {s}', json.load(open(p))))
        L += [f'## {name} (ours {cb}: {diag.grid()[cb]["IT"]} iters, batch {diag.grid()[cb]["BS"]}, lr 0.02)', '',
              '| method | W2 (sets 0-4) | W2 avg | L2 mean (sets 0-4) | L2 mean avg | L2 median (sets 0-4) | L2 median avg | train s |', '|---|---|---|---|---|---|---|---|']
        for lab, r in rows:
            L.append(f"| {lab} | {f(r['w2'])} | {np.mean(r['w2']):.4f} | {f(r['l2_mean'])} | {np.mean(r['l2_mean']):.4f} | {f(r['l2_median'])} | {np.mean(r['l2_median']):.4f} | {r.get('train_s', '-')} |")
        L.append('')
    L.append(f"floor (true vs true) per set: {f(res['floor_per_set'])}")
    open(f'{DIR}/matched_mse.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    os.makedirs(MM, exist_ok=True)
    if sys.argv[1] == 'fit':
        fit(sys.argv[2], int(sys.argv[3]))
    else:
        report()
