"""Comparison-space experiment (EDM2-S, paired vs unpaired across feature spaces): `submit` queues bank job -> designs -> 50k evals (no polling); `report` writes ../README.md."""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

CS = Path(__file__).resolve().parents[1]
X = CS.parent
ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python'
S = '.'
SPACES = ['latent', 'pixel', 'incep', 'dinos', 'dinol', 'rand']
KINDS = {'p': 'sp', 'u': 'spmmd'}
SEEDS = [123, 124]
NFES = [4, 6]
MAX_SHARD_MIN = 26.0
EDM2_OVER_MIN = 3.0
CIRCULAR = {('incep', 'fid'), ('dinol', 'fd_dinov2')}
REUSED = {('dinob', 'p'): ['ours_pu_dino_N{n}_s123', 'ours_pu_dino_N{n}_s124', 'ours_pu_dino_N{n}_s125'],
          ('dinob', 'u'): ['ours_mmd_N{n}', 'ours_mmd_sd2_N{n}', 'ours_mmd_sd3_N{n}']}


def sbatch(log, name, minutes, cmd, dep=None, mem='32G', dry=False):
    args = ['sbatch', '--parsable', '-A', 'fheide', '--gres=gpu:1', f'--mem={mem}', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}',
            f'--job-name={name}', f'--output={log}', f'--error={log}']
    if dep:
        args.append(f'--dependency=afterok:{dep}')
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && {cmd}']
    if dry:
        print(int(minutes), name, dep, cmd)
        return name
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def submit(dry, spaces=SPACES, kinds='pu', tag='', with_bank=True):
    t = json.load(open(X / 'logs' / 'ours_sanity.json'))
    call, dec = t['guided_call_s_per_1k_imgs'], t['decode_s_per_1k']
    log_dir = CS / 'logs'
    bank = sbatch(log_dir / 'bank_spaces.log', 'cs_bank', 20, f'{PY} -I {S}/edm2_img512/comparison_space/scripts/check_spaces.py', None, dry=dry) if with_bank else None
    ids = [f'bank {bank}']
    for space in spaces:
        for kind, obj in ((k, KINDS[k]) for k in kinds):
            for nfe in NFES:
                for sd in SEEDS:
                    name = f'cs_{space}_{kind}{tag}_N{nfe}_s{sd}'
                    dwall = 55 if space == 'dinol' else min(40, math.ceil(1.3 * (1500 / 60 + EDM2_OVER_MIN) + 2))
                    d = sbatch(log_dir / f'{name}.log', f'ed_{name}', dwall,
                               f'{PY} -I {S}/edm2_img512/scripts/design_edm2.py --name {name} --method ours_{name} --n {nfe} --objective {obj} --space {space} --seed {sd} --budget-s 1500', bank, dry=dry)
                    total_min = 50 * (nfe * call + dec + 5) / 60
                    k = max(1, math.ceil(total_min / MAX_SHARD_MIN))
                    while 50000 % k:
                        k += 1
                    ewall = math.ceil(1.3 * (total_min / k + 0.75) + 2)
                    shards = [sbatch(log_dir / f'{name}_eval{i}.log', f'ee_{name}_s{i}', ewall,
                                     f'{PY} -I {S}/edm2_img512/scripts/oc_edm2.py shard --control {name} --shard {i} --nshards {k} --out {X}/feats/ours_{name}_shard{i}.npz', d, dry=dry) for i in range(k)]
                    ids.append(f'{name} design {d} eval {" ".join(shards)} (design wall {int(dwall)} min, eval wall {ewall} min x {k})')
    if not dry:
        (CS / f'jobs{tag}.txt').write_text('\n'.join(ids) + '\n')
    print('\n'.join(ids))


def cell(rows, key):
    v = np.array([r[key] for r in rows])
    return f'{v.mean():.2f} +- {v.std(ddof=1) if len(v) > 1 else 0:.2f} (n={len(v)})' if len(v) else 'pending'


def report():
    rows = {}
    for line in open(X / 'results.jsonl'):
        r = json.loads(line)
        rows[r.get('method')] = r
    out = ['# Comparison-space experiment (EDM2-S guid-fid, ours3, DDIM init, 1500 s)', '',
           'Cells: mean +- sd over seeds (50k FID / FD-DINOv2); val = best validation objective in the arm own space (not comparable across spaces); it = iterations. '
           'CIRCULAR = the arm optimises the same network family that the metric measures. dinob rows are reused arms (paired: ours_pu_dino x3 seeds, unpaired: ours_mmd x3 seeds).', '',
           '| space | loss | N | FID | FD-DINOv2 | val | iters |', '|---|---|---|---|---|---|---|']
    for space in ['dinob'] + SPACES:
        for kind in 'pu':
            for nfe in NFES:
                methods = [m.format(n=nfe) for m in REUSED[(space, kind)]] if space == 'dinob' else [f'ours_cs_{space}_{kind}_N{nfe}_s{sd}' for sd in SEEDS]
                rs = [rows.get(m.replace(f'_{kind}_N', f'_{kind}f64_N'), rows.get(m)) for m in methods]
                rs = [r for r in rs if r]
                ctl = [json.load(open(X / r['control'])) for r in rs]
                val = np.mean([c['val_best'] for c in ctl]) if ctl else float('nan')
                its = np.mean([c['iters'] for c in ctl]) if ctl else float('nan')
                f = cell(rs, 'fid') + (' CIRCULAR' if (space, 'fid') in CIRCULAR else '')
                d = cell(rs, 'fd_dinov2') + (' CIRCULAR' if (space, 'fd_dinov2') in CIRCULAR else '')
                out.append(f'| {space} | {"paired" if kind == "p" else "unpaired"} | {nfe} | {f} | {d} | {val:.4g} | {its:.0f} |')
    (CS / 'README.md').write_text('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['submit', 'report'])
    pa.add_argument('--dry', action='store_true')
    pa.add_argument('--spaces', nargs='*', default=SPACES)
    pa.add_argument('--kinds', default='pu')
    pa.add_argument('--tag', default='')
    a = pa.parse_args()
    report() if a.cmd == 'report' else submit(a.dry, a.spaces, a.kinds, a.tag, with_bank=not a.tag)
