"""mb64cos _ema 50k evals (2 shards per cell, last shard merges the row), nice 0."""
import json
import math
import subprocess
from pathlib import Path

LI = Path(__file__).resolve().parents[1]
X = LI.parent
ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python'
S = 'edm2_img512/scripts'


def sbatch(log: Path, name: str, minutes: float, cmd: str) -> str:
    args = ['sbatch', '--parsable', '-A', 'fheide', '--gres=gpu:1', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}',
            '--nice=0', f'--job-name={name}', f'--output={log}', f'--error={log}',
            '--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    t = json.load(open(X / 'logs' / 'ours_sanity.json'))
    call, dec = t['guided_call_s_per_1k_imgs'], t['decode_s_per_1k']
    lines = []
    for nfe in (4, 6):
        for sd in (123, 124, 125):
            name = f'mb64cos_N{nfe}_s{sd}'
            ewall = math.ceil(1.3 * (50 * (nfe * call + dec + 5) / 60 / 2 + 0.75) + 2)
            ev = [sbatch(LI / 'logs' / f'{name}_ema_eval{i}.log', f'elv_{name}_ema_{i}', ewall,
                         f'{PY} -I {S}/oc_edm2.py shard --control {name}_ema --shard {i} --nshards 2 --out {X}/feats/ours_{name}_ema_shard{i}.npz') for i in range(2)]
            lines.append(f'{name}_ema eval {" ".join(ev)} (wall {ewall} min)')
    (LI / 'jobs_mb64cos_ema.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
