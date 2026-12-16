import subprocess
REPO = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
X = 'edm2_img512'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python'
S = f'{PY} -I {X}/scripts/../gas_endpt/scripts/gas_endpt.py'


def sb(name, minutes, cmd):
    log = f'{REPO}/{X}/gas_endpt/logs/{name}.log'
    a = ['sbatch', '-A', 'fheide', '--gres=gpu:1', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={minutes}', f'--job-name={name}',
         f'--output={log}', f'--error={log}', '--parsable', '--wrap', f'cd {REPO} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && {cmd}']
    return subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()


ids = {'check': sb('endpt_check_N4', 10, f'{S} check --n 4')}
for n in (3, 4, 5, 6):
    for m in 'ab':
        for sh in ('0,1', '2,3', '4'):
            k = len(sh.split(','))
            wall = int(1.3 * (k * 10 * (1.46 * n + 55) / 60 + k * 0.7) + 2) + 1
            ids[f'N{n}{m}_{sh}'] = sb(f'endpt_N{n}_{m}_s{sh.replace(",", "")}', wall, f'{S} shard --n {n} --mode {m} --shards {sh}')
print(ids)
