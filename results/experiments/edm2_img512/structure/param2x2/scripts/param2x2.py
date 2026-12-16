"""Parameterisation 2x2 on EDM2 (section M): arms LC (design_edm2 --sched loga) and SB (structure.py arm A4sm). CLI: check | submit | report."""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

P2 = Path(__file__).resolve().parents[1]
ST = P2.parent
X = ST.parent
ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
sys.path.insert(0, str(ST / 'scripts'))
import structure as stc  # noqa: E402
import design_edm2 as de  # noqa: E402
import oc_edm2 as oc  # noqa: E402

PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I'
REL = 'edm2_img512'
SEEDS = (123, 124, 125)
NS = (4, 6)


def check():
    """fp32 nets, 16 noises: initial rollout of LC and SB equals the DDIM rollout."""
    ctx = oc.load_ctx('cuda', dino=False)
    for m in (ctx['net'], ctx['gnet']):
        m.use_fp16 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    noise, labels = oc.seed_inputs(ctx['net'], list(range(2000000, 2000016)))
    res = {}
    for n in NS:
        sig = torch.tensor(oc.rho_sigmas(n), dtype=torch.float32, device='cuda')
        ref = stc.batched(lambda z, l: oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], z, l, sig, torch.zeros(n, n, device='cuda')), noise, labels)
        w0 = torch.tensor(np.log(oc.rho_sigmas(n)[1:n]), dtype=torch.float32, device='cuda')
        sl = de.sigmas_of(w0, 'loga')
        lc = stc.batched(lambda z, l: oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], z, l, sl, torch.zeros(n, n, device='cuda')), noise, labels)
        sb = stc.make_arm(ctx, 'A4sm', n)
        sbr = stc.batched(lambda z, l: sb.rollout(ctx, z, l), noise, labels)
        res[f'N{n}'] = dict(LC_rel=stc.rel(lc, ref), SB_rel=stc.rel(sbr, ref), LC_sigma_maxrel=float(((sl - sig).abs() / sig).max()), SB_a_maxrel=float(((torch.tensor(sb.tableau()[0], device='cuda').float() - sig).abs() / sig).max()))
    json.dump(res, open(P2 / 'check.json', 'w'), indent=1)
    print(json.dumps(res), flush=True)
    assert all(v < 1e-5 for r in res.values() for k, v in r.items() if k.endswith('_rel')), res


def sbatch(name, minutes, cmd, dep=None, gpu=True):
    log = P2 / 'logs' / f'{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', '--kill-on-invalid-dep=yes', f'--time={int(minutes)}',
            f'--job-name={name}', f'--output={log}', f'--error={log}'] + (['--gres=gpu:1'] if gpu else [])
    if dep:
        args.append(f'--dependency={dep}')
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def submit():
    t = json.load(open(X / 'logs' / 'ours_sanity.json'))
    chk = sbatch('p2_check', 10, f'{PY} {REL}/structure/param2x2/scripts/param2x2.py check')
    lines, ids, evs = [f'p2_check {chk} (wall 10 min)'], [chk], []
    for n in NS:
        total = 50 * (n * t['guided_call_s_per_1k_imgs'] + t['decode_s_per_1k'] + 5) / 60
        ew = math.ceil(1.3 * (total / 2 + 0.75) + 2)
        for s in SEEDS:
            for arm in ('LC', 'SB'):
                if arm == 'LC':
                    name = f'p2_LC_N{n}_s{s}'
                    d = sbatch(name, 39, f'{PY} {REL}/scripts/design_edm2.py --name {name} --method ours_{name} --n {n} --objective mmd --family full --sched loga --seed {s} --budget-s 1500 --variants', f'afterok:{chk}')
                    cmd = lambda i: f'{PY} {REL}/scripts/oc_edm2.py shard --control {name} --shard {i} --nshards 2 --out {X}/feats/ours_{name}_shard{i}.npz'
                else:
                    name = f'st_A4sm_N{n}_s{s}'
                    d = sbatch(name, 39, f'{PY} {REL}/structure/scripts/structure.py design --arm A4sm --n {n} --seed {s}', f'afterok:{chk}')
                    cmd = lambda i: f'{PY} {REL}/structure/scripts/structure.py shard --name {name} --shard {i} --nshards 2'
                ev = [sbatch(f'{name}_ev{i}', ew, cmd(i), f'afterok:{d}') for i in range(2)]
                evs += ev
                ids += [d] + ev
                lines.append(f'{name}: design {d} (39 min) evals {" ".join(ev)} ({ew} min each, best-on-val control only)')
    rep = sbatch('p2_report', 65, f'{PY} {REL}/structure/param2x2/scripts/param2x2.py report', 'afterany:' + ':'.join(evs), gpu=False)
    lines.append(f'report {rep} (CPU, 65 min)')
    (P2 / 'jobs.txt').write_text('\n'.join(lines) + '\n' + ' '.join(ids + [rep]) + '\n')
    print('\n'.join(lines))


def cell(arm, n, s):
    if arm == 'A1':
        return f'as_full_N{n}_s{s}', X / 'controls' / f'as_full_N{n}_s{s}.json', f'as_full_N{n}_s{s}'
    if arm == 'LC':
        return f'p2_LC_N{n}_s{s}', X / 'controls' / f'p2_LC_N{n}_s{s}.json', f'ours_p2_LC_N{n}_s{s}'
    return f'st_{arm}_N{n}_s{s}', ST / 'controls' / f'st_{arm}_N{n}_s{s}.json', f'ours_st_{arm}_N{n}_s{s}'


def stop_sigma(p):
    return float(p['sigmas'][1] if 'sigmas' in p else p['a'][1])


def report():
    rows = {}
    for l in open(X / 'results.jsonl'):
        if l.strip():
            r = json.loads(l)
            rows[r.get('method')] = r
    names = dict(A1='A1 (softmax, C)', LC='LC (log-a, C)', SB='SB (softmax, B)', A4all='A4all (log-a, B)')
    mm = lambda v: 'pending' if not v else f'{np.mean(v):.2f} +- {np.std(v):.2f} (n={len(v)})'
    lines = ['# Parameterisation 2x2 on EDM2 (section M)', '', 'Rows: best-on-val control per design, 50k FID / FD-DINOv2. Last iterate (<name>_final) saved for LC and SB but not scored (scope change); A1/A4all last-iterate not available.', '',
             '| cell | N | FID-50k | FD-DINOv2 | val MMD best (x1e-5) |', '|---|---|---|---|---|']
    stops = ['', '## N6 first-stop sigma (sigma_1, where the first step from 80 stops), per seed', '', '| cell | ' + ' | '.join(f's{s}' for s in SEEDS) + ' |', '|---|---|---|---|']
    for key in ('A1', 'LC', 'SB', 'A4all'):
        arm = {'SB': 'A4sm'}.get(key, key)
        for n in NS:
            f, d, v, st = [], [], [], []
            for s in SEEDS:
                nm, cp, meth = cell(arm, n, s)
                if meth in rows:
                    f.append(rows[meth]['fid'])
                    d.append(rows[meth]['fd_dinov2'])
                if cp.exists():
                    p = json.load(open(cp))
                    v.append(p['val_best'] * 1e5)
                    st.append(f'{stop_sigma(p):.4g}')
                else:
                    st.append('n/a')
            lines.append(f'| {names[key]} | {n} | {mm(f)} | {mm(d)} | {mm(v)} |')
            if n == 6:
                stops.append(f'| {names[key]} | ' + ' | '.join(st) + ' |')
    mono = ['', '## LC monotonicity (sigma_0 > sigma_1 > ... > sigma_N), best-on-val and last iterate', '', '| control | monotone | sigmas |', '|---|---|---|']
    for n in NS:
        for s in SEEDS:
            for suf in ('', '_final'):
                p = X / 'controls' / f'p2_LC_N{n}_s{s}{suf}.json'
                if p.exists():
                    sg = json.load(open(p))['sigmas']
                    mono.append(f'| p2_LC_N{n}_s{s}{suf} | {all(np.diff(sg) < 0)} | {[round(x, 4) for x in sg]} |')
    (P2 / 'README.md').write_text('\n'.join(lines + stops + mono) + '\n')
    print('\n'.join(lines + stops + mono), flush=True)


if __name__ == '__main__':
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['check', 'submit', 'report'])
    globals()[pa.parse_args().cmd]()
