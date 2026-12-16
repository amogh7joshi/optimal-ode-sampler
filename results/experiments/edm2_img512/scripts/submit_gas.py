"""Submits the GS/GAS EDM2 pipeline: refs job (precheck + Heun-64 budget-A teacher) -> resumable training chains -> 50k eval shards (5 x 10k, packed 2+2+1)."""
import math
import subprocess

REPO = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
X = 'edm2_img512'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python'
SCRIPT = f'{PY} -I {X}/scripts/gas_edm2.py'
# measured GS s/it on H100 (check job 5339046: N3 0.576, N6 1.084; N4/N5 interpolated); GAS assumed 1.7x GS until its precheck timing is read
GS_S_IT = {3: 0.576, 4: 0.745, 5: 0.915, 6: 1.084}
GAS_FACTOR = 1.7
LINK_TRAIN_S = 26 * 60
SPARE_LINKS = 2


def sbatch(name, minutes, cmd, dep=None):
    log = f'{REPO}/{X}/logs/{name}.log'
    args = ['sbatch', '-A', 'fheide', '--gres=gpu:1', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={minutes}', f'--job-name={name}',
            f'--output={log}', f'--error={log}', '--parsable']
    if dep:
        args.append(f'--dependency={dep}')
    args += ['--wrap', f'cd {REPO} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && {cmd}']
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout.strip().split(';')[0]


def eval_jobs(name, nfe, dep):
    per_1k_min = (1.46 * nfe + 55) / 60
    ids = []
    for shards in ['0,1', '2,3', '4']:
        n = len(shards.split(','))
        wall = math.ceil(1.3 * (n * 10 * per_1k_min + n * 0.7) + 2)
        ids.append(sbatch(f'gas_eval_{name}_s{shards.replace(",", "")}', wall, f'{SCRIPT} shard --name {name} --shards {shards} --nshards 5', f'afterok:{dep}' if dep else None))
    return ids


def main():
    ids = []
    refs = sbatch('gas_refs', 28, f'{SCRIPT} refs --part 0 --n-per-job 5000')
    ids.append(refs)
    students = [('gs', 'A', n) for n in (3, 4, 5, 6)] + [('gas', 'A', n) for n in (3, 4, 5, 6)]
    students += [('gs', 'B', n) for n in (3, 4, 5, 6)] + [('gas', 'B', n) for n in (3, 4, 5, 6)] + [('gsmmd', 'B', n) for n in (4, 6)]
    for mode, budget, nfe in students:
        name = f'{mode}_{budget}_N{nfe}'
        if budget == 'A':
            s_it = GS_S_IT[nfe] * (GAS_FACTOR if mode == 'gas' else 1.0)
            links, cap, wall = math.ceil(30000 * s_it / LINK_TRAIN_S) + SPARE_LINKS, 27, 40
        else:
            links, cap, wall = 1 + 1, 30, 39
        prev = refs
        for k in range(links):
            dep = f'afterok:{refs}' if k == 0 else f'afterany:{prev}'
            prev = sbatch(f'gas_train_{name}_{k}', wall, f'{SCRIPT} train --mode {mode} --budget {budget} --nfe {nfe} --cap-min {cap}', dep)
            ids.append(prev)
        ids += eval_jobs(name, nfe, prev)
    with open(f'{REPO}/{X}/logs/gas_jobs.txt', 'w') as f:
        f.write(' '.join(ids) + '\n')
    print(len(ids), 'jobs:', ' '.join(ids))


if __name__ == '__main__':
    main()
