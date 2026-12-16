"""V8 paired DINO + unpaired cubic MMD (dino_mmd, gamma 1) in headline form, final + ema scored; template: EDM2 headline MMD designs rerun with --variants (last iterate = headline rule): design -> 50k eval of <name>_final only (2 shards; the last shard merges the row)."""
import json
import math
import subprocess
from pathlib import Path

LI = Path(__file__).resolve().parents[1]
X = LI.parent
ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python'
S = 'edm2_img512/scripts'
SEEDS = [123, 124]
NFES = [4, 6]


def sbatch(log, name, minutes, cmd, dep=None):
    args = ['sbatch', '--parsable', '-A', 'fheide', '--deadline=2026-12-10T10:30:00', '--nice=330', '--gres=gpu:1', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}',
            f'--job-name={name}', f'--output={log}', f'--error={log}']
    if dep:
        args.append(f'--dependency=afterok:{dep}')
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def main():
    t = json.load(open(X / 'logs' / 'ours_sanity.json'))
    call, dec = t['guided_call_s_per_1k_imgs'], t['decode_s_per_1k']
    lines = []
    for nfe in NFES:
        for sd in SEEDS:
            name = f'v8dinommd_N{nfe}_s{sd}'
            d = sbatch(LI / 'logs' / f'{name}.log', f'el_{name}', 39,
                       f'{PY} -I {S}/design_edm2.py --name {name} --method ours_{name} --n {nfe} --objective dino_mmd --seed {sd} --budget-s 1500 --variants', '5355936')
            total = 50 * (nfe * call + dec + 5) / 60
            k = 2
            ewall = math.ceil(1.3 * (total / k + 0.75) + 2)
            ev = [sbatch(LI / 'logs' / f'{name}_{v}_eval{i}.log', f'elv_{name}_{v}_{i}', ewall,
                         f'{PY} -I {S}/oc_edm2.py shard --control {name}_{v} --shard {i} --nshards {k} --out {X}/feats/ours_{name}_{v}_shard{i}.npz', d) for v in ('final', 'ema') for i in range(k)]
            lines.append(f'{name} design {d} eval {" ".join(ev)} (walls 39 / {ewall} min)')
    (LI / 'jobs_v8dinommd.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
