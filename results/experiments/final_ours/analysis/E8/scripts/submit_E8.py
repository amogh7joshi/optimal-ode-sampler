"""Submit E8 (EDM2 N4 seed 123, recipe B, design batch 8 / 128; 32 = FINAL B finB_N4_s123 reused), nice 50. Includes the chunked exact-gradient fallback on OOM (structure.py design). CLI: submit."""
import json
import subprocess
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1]
OC = A.parents[2]
sys.path.insert(0, str(OC / 'final_ours' / 'edm2' / 'scripts'))
import final_edm2 as fe  # noqa: E402

ME = str(Path(__file__).relative_to(fe.ROOT))
CTL, RES = A / 'controls', A / 'results.jsonl'
NICE = 50


def sbatch(name, minutes, cmd, dep=None, gpu=True):
    log = A / 'logs' / f'{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}', f'--nice={NICE}', f'--job-name=E8_{name}',
            f'--output={log}', f'--error={log}', '--kill-on-invalid-dep=yes'] + (['--gres=gpu:1'] if gpu else [])
    if dep:
        args.append(f'--dependency={dep}')
    args += ['--wrap', f'cd {fe.ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def submit():
    jobs, ds, es = {}, [], []
    for mb in (8, 128):
        nm = f'E8_mb{mb}_N4_s123'
        d = sbatch(nm, 42, f'{fe.PY} {fe.STRUCT} design --arm A4no2 --n 4 --seed 123 --objective mmd_patch --variants --mb {mb} --name {nm} --ctl-dir {CTL}')
        sh = [sbatch(f'{nm}_ema_50k{i}', fe.eval_walls(4)[1], f'{fe.PY} {fe.STRUCT} shard --name {nm}_ema --shard {i} --nshards 2 --num-images 50000 --seed-start 0 --suffix _50k --ctl-dir {CTL} --results {RES}', f'afterok:{d}') for i in range(2)]
        jobs[nm] = dict(design=d, ema_50k=sh)
        ds.append(d)
        es += sh
    h = sbatch('heldout', 30, f'{fe.PY} {ME.replace("submit_E8", "table")} heldout', 'afterany:' + ':'.join(ds))
    jobs['heldout'] = h
    jobs['table'] = sbatch('table', 10, f'{fe.PY} {ME.replace("submit_E8", "table")} table', 'afterany:' + ':'.join(es + [h]), gpu=False)
    json.dump(jobs, open(A / 'jobs.json', 'w'), indent=1)
    print(json.dumps(jobs))


if __name__ == '__main__':
    submit()
