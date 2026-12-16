"""Submit one GPU job per control (all costs) plus fp32 identity jobs and a CPU aggregate job. Usage: submit.py WALL_N4_MIN WALL_N6_MIN."""
import subprocess
import sys
from pathlib import Path

X = Path(__file__).resolve().parents[2]
PMP = X / 'pmp'
ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I'
SCRIPT = 'edm2_img512/pmp/scripts/pmp_measure.py'


def controls(n):
    names = [f'{b}_N{n}' for b in ('mse', 'mmd', 'mmd_sd2', 'mmd_sd3', 'mmdxi')] + [f'pu_dino_N{n}_s123']
    names += [f'as_full_N{n}_s{s}' for s in (123, 124, 125)] + [f'st_{a}_N{n}_s123' for a in ('A4all', 'A4no2', 'A4no3')]
    return [f'ddim_N{n}'] + names


def sbatch(name, minutes, cmd, dep=None, gpu=True):
    log = PMP / 'logs' / f'{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}', f'--job-name=pmp_{name}',
            f'--output={log}', f'--error={log}'] + (['--gres=gpu:1'] if gpu else [])
    if dep:
        args.append(f'--dependency={dep}')
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def main():
    walls = {4: int(sys.argv[1]), 6: int(sys.argv[2])}
    jobs, lines = [], []
    for n in (4, 6):
        for c in controls(n):
            j = sbatch(c, walls[n], f'{PY} {SCRIPT} run --control {c}')
            jobs.append(j)
            lines.append(f'{c}: {j} wall {walls[n]}')
        c = f'mmd_N{n}'
        j = sbatch(c + '_fp32', 30, f'{PY} {SCRIPT} run --control {c} --fp32 --costs mmd --stages p1 --n 256')
        jobs.append(j)
        lines.append(f'{c}_fp32: {j} wall 30')
    j = sbatch('aggregate', 20, f'{PY} {SCRIPT} aggregate', 'afterany:' + ':'.join(jobs), gpu=False)
    lines.append(f'aggregate: {j} (afterany all)')
    (PMP / 'jobs.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
