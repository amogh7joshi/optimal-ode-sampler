"""Submit refs-dependent designs (mse | mmd | mmd+xi, NFE 3,4,5,6,8,10) -> sharded 50k evals -> merge, chained by afterok; walls from logs/ours_sanity.json timing."""
import argparse
import json
import math
import subprocess
from pathlib import Path

X = Path(__file__).resolve().parents[1]
ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I'
S = 'edm2_img512/scripts'
NFES = [3, 4, 5, 6, 8, 10]
VARIANTS = [('mse', 'mse', ''), ('mmd', 'mmd', ''), ('mmdxi', 'mmd', '--xi')]
MAX_SHARD_MIN = 26.0


def sbatch(name, minutes, cmd, dep=None, dry=False):
    log = X / 'logs' / f'{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--gres=gpu:1', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}',
            f'--job-name={name}', f'--output={log}', f'--error={log}']
    if dep:
        args.append(f'--dependency=afterok:{dep}')
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && {cmd}']
    if dry:
        print(minutes, name, dep, cmd)
        return name
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--refs-jobs', required=True)
    pa.add_argument('--budget-s', type=float, default=1500)
    pa.add_argument('--dry', action='store_true')
    a = pa.parse_args()
    t = json.load(open(X / 'logs' / 'ours_sanity.json'))
    call, dec = t['guided_call_s_per_1k_imgs'], t['decode_s_per_1k']
    jobs = []
    for nfe in NFES:
        for tag, obj, flag in VARIANTS:
            name = f'{tag}_N{nfe}'
            over_min = (60 + 1.256 * (nfe * call + dec + 10) + 2 * 60) / 60
            dwall = math.ceil(1.3 * (a.budget_s / 60 + over_min) + 2)
            assert dwall <= 40, (name, dwall)
            d = sbatch(f'ours_design_{name}', dwall, f'{PY} {S}/design_edm2.py --name {name} --method ours_{name} --n {nfe} --objective {obj} {flag} --budget-s {a.budget_s}',
                       a.refs_jobs, a.dry)
            per1k = nfe * call + dec + 5
            total_min = 50 * per1k / 60
            k = max(1, math.ceil(total_min / MAX_SHARD_MIN))
            while 50000 % k:
                k += 1
            ewall = math.ceil(1.3 * (total_min / k + 0.75) + 2)
            shards = [sbatch(f'ours_eval_{name}_s{i}', ewall, f'{PY} {S}/oc_edm2.py shard --control {name} --shard {i} --nshards {k} --out {X}/feats/ours_{name}_shard{i}.npz',
                             d, a.dry) for i in range(k)]
            m = 'merged by last shard'
            jobs += [d] + shards
            print(f'{name}: design {d} ({dwall} min) eval {k}x{ewall} min {shards} merge {m}', flush=True)
    print(' '.join(jobs))
    if not a.dry:
        (X / 'logs' / 'ours_jobs.txt').write_text(' '.join(jobs) + '\n')


if __name__ == '__main__':
    main()
