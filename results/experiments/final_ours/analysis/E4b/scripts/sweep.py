"""E4b EDM2-S guid-fid N4 endpoint-only sweep: FINAL B EMA controls (original finB_N4_s12x_ema), grid a_1..a_3 and B fixed, only a_N = sigma_N replaced, no retraining.
Convention c1 (training constraint, as E4): B_{N,N-1} absorbs the row-sum change, B_{N,N-1} = 1 - a_N/a_0 - sum_{j<N-1} B_Nj; dx/da_N = z - F_{N-1}/a_0.
a_N enters no network call (tau = a_0..a_{N-1}), so F_j come from one rollout per split and every sigma_N reuses them.
CLI: jgrad --seed S --split test|val --chunk i --nchunks k | fid10k --seed S --chunk i --nchunks k | mmdfix | fid50k_submit --seed S | collect."""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
R = Path(ROOT) / '.'
E4B = R / 'final_ours' / 'analysis' / 'E4b'
sys.path.insert(0, str(R / 'edm2_img512' / 'structure' / 'scripts'))
import structure as st  # noqa: E402

oc, de, ec = st.oc, st.de, st.ec
CTL = R / 'final_ours' / 'edm2' / 'controls'
TC = R / 'final_ours' / 'edm2' / 'termcost' / 'controls'
SEEDS, N = (123, 124, 125), 4
VAL_SEED, VAL_N = 9000000, 10000
BS = 8
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I'
ME = 'final_ours/analysis/E4b/scripts/sweep.py'


def control(path):
    return json.load(open(path))


def grid(aL):
    lo = np.geomspace(0.002, 0.6 * aL, 5)[:-1]
    mid = aL * np.linspace(0.6, 1.4, 11)
    mid[5] = aL
    hi = np.geomspace(1.4 * aL, 0.1, 5)[1:]
    return sorted(set([float(v) for v in np.concatenate([lo, mid, hi])] + [aL, 0.002]))


def tableau(p, aN):
    a = np.array(p['a'], dtype=np.float64)
    a[-1] = aN
    return st.Tableau(a, np.array(p['B']), np.array(p['tau']), st.CONS['A4no2'], torch.float32)


def stages(ctx, p, noise, labels, batch=125, keep_cpu=False):
    """F_j (j < N) and z for one rollout of the control's grid (a_N irrelevant)."""
    a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device='cuda') for k in ('a', 'B', 'tau'))
    Fs = [[] for _ in range(len(tau))]
    with torch.no_grad():
        for i in range(0, len(noise), batch):
            z, lab, F = noise[i:i + batch].cuda(), labels[i:i + batch].cuda(), []
            for k in range(len(tau)):
                u = a[k] * z
                for j in range(k):
                    u = u + B[k, j] * F[j]
                F.append(oc.guided(ctx['net'], ctx['gnet'], ctx['w'], u, tau[k], lab))
            for j in range(len(tau)):
                Fs[j].append(F[j].cpu() if keep_cpu else F[j])
    return [torch.cat(f) for f in Fs]


def last_row(T, z, F):
    a, B, _ = T.build()
    return a[-1] * z + sum(B[-1, j] * F[j] for j in range(len(F)))


def jgrad_point(ctx, bank, T, z, F, autograd=False):
    with torch.no_grad():
        x = last_row(T, z, F)
        f = torch.cat([ctx['feat'](x[i:i + 64], patch=True) for i in range(0, len(x), 64)])
    f = f.double().requires_grad_(True)
    J = oc.mmd2(f, bank)
    gf = torch.autograd.grad(J, f)[0]
    sc = 1.0 / max(float(gf.pow(2).mean().sqrt()), 1e-300)
    G = torch.zeros_like(x)
    for i in range(0, len(x), BS):
        xc = x[i:i + BS].detach().requires_grad_(True)
        ctx['feat'](xc, grad=True, patch=True, chunk=2).backward((gf[i:i + BS] * sc).float())
        G[i:i + BS] = xc.grad
    a0 = float(T.build()[0][0])
    d = z - F[-1] / a0
    out = dict(J=float(J), dJ_dsigmaN_closed=float((d.double() * G.double()).sum()) / sc)
    if autograd:
        xl = last_row(T, z, F)
        g = torch.autograd.grad((xl.double() * G.double()).sum() / sc, T.la)[0]
        aN = float(T.build()[0][-1])
        out['dJ_dsigmaN_autograd'] = float(g[-1]) / aN
    return out


def load(split):
    ctx = oc.load_ctx(st.DEV)
    noise, labels, _ = de.load_split(ctx, str(oc.REFS), split)
    bank = de.patch_bank(ctx, str(oc.REFS)).double()
    return ctx, noise, labels, bank


def jgrad(seed, split, chunk, nchunks):
    p = control(CTL / f'finB_N{N}_s{seed}_ema.json')
    aL = float(p['a'][-1])
    pts = grid(aL)
    mine = pts[chunk::nchunks]
    spot = {pts[0], aL, pts[-1]}
    ctx, noise, labels, bank = load(split)
    F = stages(ctx, p, noise, labels)
    z = noise.cuda()
    out = {}
    for s in mine:
        t0 = time.time()
        r = jgrad_point(ctx, bank, tableau(p, s), z, F, autograd=s in spot)
        out[repr(s)] = dict(sigma_N=s, **r, n=len(z), split=split)
        print(seed, split, s, r, f'{time.time() - t0:.0f}s', flush=True)
        json.dump(out, open(E4B / 'parts' / f'jgrad_s{seed}_{split}_c{chunk}.json', 'w'), indent=1)


def mmdfix():
    ctx, noise, labels, bank = load('test')
    z = noise.cuda()
    out = {}
    for seed in SEEDS:
        p = control(TC / f'tc_mmdfix_N{N}_s{seed}_ema.json')
        F = stages(ctx, p, noise, labels)
        r = jgrad_point(ctx, bank, tableau(p, 0.002), z, F, autograd=True)
        out[str(seed)] = dict(sigma_N=0.002, **r, control=f'tc_mmdfix_N{N}_s{seed}_ema')
        print('mmdfix', seed, r, flush=True)
    json.dump(out, open(E4B / 'mmdfix_nu.json', 'w'), indent=1)


def fid10k(seed, chunk, nchunks):
    p = control(CTL / f'finB_N{N}_s{seed}_ema.json')
    pts = grid(float(p['a'][-1]))[chunk::nchunks]
    ctx = oc.load_ctx(st.DEV, dino=False)
    seeds = list(range(VAL_SEED, VAL_SEED + VAL_N))
    zs, ls = [], []
    for i in range(0, VAL_N, 500):
        z, lab = oc.seed_inputs(ctx['net'], seeds[i:i + 500])
        zs.append(z.cpu())
        ls.append(lab.cpu())
    noise, labels = torch.cat(zs), torch.cat(ls)
    F = stages(ctx, p, noise, labels, keep_cpu=True)
    out = {}
    for s in pts:
        t0 = time.time()
        T = tableau(p, s)
        stats = ec.StreamStats()
        with torch.no_grad():
            for i in range(0, VAL_N, 64):
                x = last_row(T, noise[i:i + 64].cuda(), [f[i:i + 64].cuda() for f in F])
                stats.update(ec.decode(ctx['encoder'], x))
        path = E4B / 'parts' / f'stats_s{seed}_{s:.6g}.npz'
        stats.save(str(path))
        m = ec.metrics(ec.merge_shards([path]))
        out[repr(s)] = dict(sigma_N=s, fid10k=float(m['fid']), fd_dinov2_10k=float(m['fd_dinov2']), seeds=f'{VAL_SEED}-{VAL_SEED + VAL_N - 1}')
        print(seed, s, out[repr(s)], f'{time.time() - t0:.0f}s', flush=True)
        json.dump(out, open(E4B / 'parts' / f'fid10k_s{seed}_c{chunk}.json', 'w'), indent=1)


def sbatch(name, minutes, cmd, dep=None):
    log = E4B / 'logs' / f'{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=64G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={minutes}', '--nice=0', '--gres=gpu:1',
            f'--job-name={name}', f'--output={log}', f'--error={log}'] + ([f'--dependency={dep}'] if dep else [])
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def merged(seed, kind):
    out = {}
    for f in sorted((E4B / 'parts').glob(f'{kind}_s{seed}_*.json')):
        out.update(json.load(open(f)))
    return out


def fid50k_submit(seed):
    """FID-50k (seeds 0-49999) via structure.py shard at sigma_N = 0.002, the learned a_N and the FID-10k argmin; control JSONs with the c1 row."""
    p = control(CTL / f'finB_N{N}_s{seed}_ema.json')
    f10 = merged(seed, 'fid10k')
    smin = min(f10.values(), key=lambda r: r['fid10k'])['sigma_N']
    ids = []
    for tag, s in (('fix0p002', 0.002), ('learned', float(p['a'][-1])), ('fid10kmin', smin)):
        a, B, tau = (v.detach().cpu().numpy() for v in tableau(p, s).build(torch.float64))
        c = dict(p, a=a.tolist(), B=B.tolist(), tau=tau.tolist(), name=f'e4b_N{N}_s{seed}_{tag}', method=f'ours_e4b_N{N}_s{seed}_{tag}', sigma_N_override=s, convention='c1')
        json.dump(c, open(E4B / 'controls' / f'{c["name"]}.json', 'w'), indent=1)
        for i in range(2):
            ids.append(sbatch(f'e4b_50k_s{seed}_{tag}_{i}', 45, f'{PY} {R.relative_to(ROOT)}/edm2_img512/structure/scripts/structure.py shard --name {c["name"]} --shard {i} --nshards 2 --num-images 50000 --seed-start 0 --suffix _50k --ctl-dir {E4B / "controls"} --results {E4B / "results50k.jsonl"}'))
    print(seed, smin, ids, flush=True)
    return ids


def collect():
    L = ['# E4b EDM2-S guid-fid N4 endpoint-only sweep (FINAL B EMA, grid and B fixed, only sigma_N replaced; convention c1: B_{N,N-1} absorbs -dsigma/a_0)', '',
         'J = mmd_patch fp64; held-out = refs_ours test (1000 noises), val = refs_ours val (256, best-iterate split). dJ/dsigma_N closed form = sum <grad_x J, z - F_{N-1}/a_0>. FID-10k / FD-DINOv2-10k on seeds 9000000-9009999.', '']
    res = {}
    for seed in SEEDS:
        aL = float(control(CTL / f'finB_N{N}_s{seed}_ema.json')['a'][-1])
        jt, jv, f10 = merged(seed, 'jgrad').items(), None, merged(seed, 'fid10k')
        jt = {k: v for k, v in merged(seed, 'jgrad').items()}
        test = {float(k): v for k, v in json.load(open(E4B / 'parts' / f'jgrad_s{seed}_test_c0.json')).items()} if False else {}
        for f in (E4B / 'parts').glob(f'jgrad_s{seed}_test_c*.json'):
            test.update({v['sigma_N']: v for v in json.load(open(f)).values()})
        val = {}
        for f in (E4B / 'parts').glob(f'jgrad_s{seed}_val_c*.json'):
            val.update({v['sigma_N']: v for v in json.load(open(f)).values()})
        fid = {v['sigma_N']: v for v in f10.values()}
        pts = sorted(set(test) | set(val) | set(fid))
        rows = [dict(sigma_N=s, J_test=test.get(s, {}).get('J'), dJ_test=test.get(s, {}).get('dJ_dsigmaN_closed'), dJ_test_auto=test.get(s, {}).get('dJ_dsigmaN_autograd'),
                     J_val=val.get(s, {}).get('J'), dJ_val=val.get(s, {}).get('dJ_dsigmaN_closed'), dJ_val_auto=val.get(s, {}).get('dJ_dsigmaN_autograd'),
                     fid10k=fid.get(s, {}).get('fid10k'), fd10k=fid.get(s, {}).get('fd_dinov2_10k')) for s in pts]
        summ = dict(learned_aN=aL)
        for key, dk in (('test', 'dJ_test'), ('val', 'dJ_val')):
            rr = [r for r in rows if r[f'J_{key}'] is not None]
            if rr:
                summ[f'J_min_{key}'] = min(rr, key=lambda r: r[f'J_{key}'])['sigma_N']
                cross = [(a['sigma_N'], a[dk], b['sigma_N'], b[dk]) for a, b in zip(rr, rr[1:]) if a[dk] is not None and b[dk] is not None and a[dk] < 0 <= b[dk]]
                summ[f'zero_cross_{key}'] = [dict(lo=lo, dlo=dlo, hi=hi, dhi=dhi, interp=lo - dlo * (hi - lo) / (dhi - dlo)) for lo, dlo, hi, dhi in cross]
                at = [r for r in rr if abs(r['sigma_N'] - aL) < 1e-12]
                summ[f'dJ_at_learned_{key}'] = at[0][dk] if at else None
        rf = [r for r in rows if r['fid10k'] is not None]
        if rf:
            summ['fid10k_min'] = min(rf, key=lambda r: r['fid10k'])['sigma_N']
        res[seed] = dict(summary=summ, rows=rows)
        f = lambda v: '-' if v is None else f'{v:.4e}'
        g = lambda v: '-' if v is None else f'{v:.3f}'
        L += [f'## seed {seed} (learned a_N = {aL:.6g})', '', json.dumps(summ), '', '| sigma_N | J held-out | dJ/dsigma held-out | (autograd) | J val | dJ/dsigma val | (autograd) | FID-10k | FD-DINOv2-10k |', '|---|---|---|---|---|---|---|---|---|']
        L += [f"| {r['sigma_N']:.6g} | {f(r['J_test'])} | {f(r['dJ_test'])} | {f(r['dJ_test_auto'])} | {f(r['J_val'])} | {f(r['dJ_val'])} | {f(r['dJ_val_auto'])} | {g(r['fid10k'])} | {g(r['fd10k'])} |" for r in rows]
        L.append('')
    if (E4B / 'mmdfix_nu.json').exists():
        m = json.load(open(E4B / 'mmdfix_nu.json'))
        e4 = {'123': -2.622e-4, '124': -2.398e-4, '125': -2.315e-4}
        L += ['## mmdfix (termcost, sigma_N = 0.002) recompute vs E4', '', '| seed | J held-out | dJ/dsigma closed | autograd | E4 nu |', '|---|---|---|---|---|']
        L += [f"| {s} | {r['J']:.4e} | {r['dJ_dsigmaN_closed']:.4e} | {r.get('dJ_dsigmaN_autograd', float('nan')):.4e} | {e4[s]:.4e} |" for s, r in m.items()]
        res['mmdfix'] = m
    if (E4B / 'results50k.jsonl').exists():
        L += ['', '## FID-50k (seeds 0-49999)', '', '| control | sigma_N | FID-50k | FD-DINOv2-50k |', '|---|---|---|---|']
        for line in open(E4B / 'results50k.jsonl'):
            q = json.loads(line)
            L.append(f"| {q['method']} | {q['sigma_N']:.6g} | {q['fid']:.3f} | {q['fd_dinov2']:.2f} |")
    json.dump(res, open(E4B / 'results.json', 'w'), indent=1)
    (E4B / 'README.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)


def submit():
    for d in ('parts', 'logs', 'controls'):
        (E4B / d).mkdir(parents=True, exist_ok=True)
    jobs = {}
    for seed in SEEDS:
        for c in range(4):
            jobs[f'test_s{seed}_c{c}'] = sbatch(f'e4b_jt_s{seed}_c{c}', 60, f'{PY} {ME} jgrad --seed {seed} --split test --chunk {c} --nchunks 4')
        jobs[f'val_s{seed}'] = sbatch(f'e4b_jv_s{seed}', 60, f'{PY} {ME} jgrad --seed {seed} --split val --chunk 0 --nchunks 1')
        for c in range(4):
            jobs[f'fid10k_s{seed}_c{c}'] = sbatch(f'e4b_f10_s{seed}_c{c}', 60, f'{PY} {ME} fid10k --seed {seed} --chunk {c} --nchunks 4')
    jobs['mmdfix'] = sbatch('e4b_mmdfix', 60, f'{PY} {ME} mmdfix')
    json.dump(jobs, open(E4B / 'jobs.json', 'w'), indent=1)
    print(json.dumps(jobs), flush=True)


if __name__ == '__main__':
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['submit', 'jgrad', 'fid10k', 'mmdfix', 'fid50k_submit', 'collect', 'grid'])
    pa.add_argument('--seed', type=int)
    pa.add_argument('--split', default='test')
    pa.add_argument('--chunk', type=int, default=0)
    pa.add_argument('--nchunks', type=int, default=1)
    a = pa.parse_args()
    if a.cmd == 'submit':
        submit()
    elif a.cmd == 'jgrad':
        jgrad(a.seed, a.split, a.chunk, a.nchunks)
    elif a.cmd == 'fid10k':
        fid10k(a.seed, a.chunk, a.nchunks)
    elif a.cmd == 'mmdfix':
        mmdfix()
    elif a.cmd == 'fid50k_submit':
        fid50k_submit(a.seed)
    elif a.cmd == 'grid':
        for s in SEEDS:
            print(s, [round(v, 5) for v in grid(float(control(CTL / f'finB_N{N}_s{s}_ema.json')['a'][-1]))])
    else:
        collect()
