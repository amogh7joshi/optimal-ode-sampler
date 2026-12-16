"""Submit S-section variants: design (1500 s) -> 50k eval of <name>_final and <name>_ema (2 shards each). Usage: submit_variants.py v3 v4a v4b v5 [v2]; every job carries --deadline (15:30Z Dec 10)."""
import json
import math
import subprocess
import sys
from pathlib import Path

V = Path(__file__).resolve().parents[1]
X = V.parent
ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python'
S = 'edm2_img512/scripts'
DEADLINE = '2026-12-10T10:30:00'
SEEDS = [123, 124]
NFES = [4, 6]
VARIANTS = {'v2': ('v2free', '--objective mmd --free-start --free-end'), 'v3': ('v3xi', '--objective mmd --xi'), 'v4a': ('v4a', '--objective mmd_patch'),
            'v4b': ('v4b', '--objective spmmd --space dinoml'), 'v5': ('v5fd', '--objective fd'), 'v8': ('v8dinommd', '--objective dino_mmd')}


def sbatch(log, name, minutes, cmd, dep=None):
    args = ['sbatch', '--parsable', '-A', 'fheide', '--gres=gpu:1', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}', f'--deadline={DEADLINE}',
            f'--job-name={name}', f'--output={log}', f'--error={log}']
    if dep:
        args.append(f'--dependency=afterok:{dep}')
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def main():
    t = json.load(open(X / 'logs' / 'ours_sanity.json'))
    call, dec = t['guided_call_s_per_1k_imgs'], t['decode_s_per_1k']
    lines = []
    for key in sys.argv[1:]:
        prefix, flags = VARIANTS[key]
        for nfe in NFES:
            for sd in SEEDS:
                name = f'{prefix}_N{nfe}_s{sd}'
                d = sbatch(V / 'logs' / f'{name}.log', f'sv_{name}', 39, f'{PY} -I {S}/design_edm2.py --name {name} --method ours_{name} --n {nfe} {flags} --seed {sd} --budget-s 1500 --variants')
                ewall = math.ceil(1.3 * (50 * (nfe * call + dec + 5) / 60 / 2 + 0.75) + 2)
                ev = []
                for tag in ('final', 'ema'):
                    ev += [sbatch(V / 'logs' / f'{name}_{tag}_eval{i}.log', f'sve_{name}_{tag}_{i}', ewall,
                                  f'{PY} -I {S}/oc_edm2.py shard --control {name}_{tag} --shard {i} --nshards 2 --out {X}/feats/ours_{name}_{tag}_shard{i}.npz', d) for i in range(2)]
                lines.append(f'{name} design {d} eval(final0 final1 ema0 ema1) {" ".join(ev)} (walls 39 / {ewall} min)')
    with open(V / 'jobs.txt', 'a') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
