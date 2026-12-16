"""Submit paired-DINO and paired-L1 designs (EDM2-S + SiT g1375c4; NFE 4,6; seeds 123-125) and their 50k evals; no polling."""
import argparse
import json
import math
import subprocess
from pathlib import Path

O = Path(__file__).resolve().parents[2]
X = O / 'edm2_img512'
ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python'
S = '.'
OBJS = ['dino', 'l1']
SEEDS = [123, 124, 125]
NFES = [4, 6]
MAX_SHARD_MIN = 26.0


def sbatch(log, name, minutes, cmd, dep=None, mem='32G', dry=False):
    args = ['sbatch', '--parsable', '-A', 'fheide', '--gres=gpu:1', f'--mem={mem}', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}',
            f'--job-name={name}', f'--output={log}', f'--error={log}']
    if dep:
        args.append(f'--dependency=afterok:{dep}')
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && {cmd}']
    if dry:
        print(minutes, name, dep, cmd)
        return name
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--edm2-over-min', type=float, required=True)
    pa.add_argument('--sit-over-min', type=float, required=True)
    pa.add_argument('--dry', action='store_true')
    a = pa.parse_args()
    t = json.load(open(X / 'logs' / 'ours_sanity.json'))
    call, dec = t['guided_call_s_per_1k_imgs'], t['decode_s_per_1k']
    jobs = []
    for obj in OBJS:
        for nfe in NFES:
            for sd in SEEDS:
                name = f'pu_{obj}_N{nfe}_s{sd}'
                dwall = min(40, math.ceil(1.3 * (1500 / 60 + a.edm2_over_min) + 2))
                d = sbatch(X / 'logs' / f'{name}.log', f'ed_{name}', dwall,
                           f'{PY} -I {S}/edm2_img512/scripts/design_edm2.py --name {name} --method ours_{name} --n {nfe} --objective {obj} --seed {sd} --budget-s 1500', None, dry=a.dry)
                per1k = nfe * call + dec + 5
                total_min = 50 * per1k / 60
                k = max(1, math.ceil(total_min / MAX_SHARD_MIN))
                while 50000 % k:
                    k += 1
                ewall = math.ceil(1.3 * (total_min / k + 0.75) + 2)
                shards = [sbatch(X / 'logs' / f'{name}_eval{i}.log', f'ee_{name}_s{i}', ewall,
                                 f'{PY} -I {S}/edm2_img512/scripts/oc_edm2.py shard --control {name} --shard {i} --nshards {k} --out {X}/feats/ours_{name}_shard{i}.npz', d, dry=a.dry) for i in range(k)]
                jobs += [d] + shards
                print('edm2', name, d, shards, flush=True)
    C = f'{S}/sit_xl2/controlled'
    B = f'{S}/sit_xl2/bench'
    for obj in OBJS:
        for nfe in NFES:
            for sd in SEEDS:
                name = f'g1375c4_pu_{obj}_N{nfe}_s{sd}'
                dwall = min(40, math.ceil(1.3 * (1800 / 60 + a.sit_over_min) + 2))
                d = sbatch(O / 'sit_xl2' / 'controlled' / 'logs' / f'd_{name}.log', f'd_{name}', dwall,
                           f'SIT_GUIDANCE=g1375c4 {PY} -u {C}/scripts/design2.py --name {name} --n {nfe} --init euler --objective {obj} --bank teacher --seed {sd} --budget-s 1800', None, '64G', a.dry)
                shards = [sbatch(O / 'sit_xl2' / 'bench' / 'logs' / f'g_g1375c4_ctl_{name}_{i}.log', f'g_{name}_{i}', 40,
                                 f'SIT_GUIDANCE=g1375c4 {PY} -u {B}/scripts/gen_arm.py --arm ctl_{name} --cfg 1.375 --cfg-all-channels --shard {i} --adm', d, '64G', a.dry) for i in range(5)]
                jobs += [d] + shards
                print('sit', name, d, shards, flush=True)
    print(' '.join(jobs))


if __name__ == '__main__':
    main()
