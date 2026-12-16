"""Section T (reduced scope): C3/C5 check -> designs -> 10k-val scoring (final + ema), 10k-val scoring of existing configs, report job; all --nice 0, --deadline 15:30Z."""
import re
import subprocess
from pathlib import Path

SEARCH = Path(__file__).resolve().parents[1]
X = SEARCH.parent
ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python'
S = 'edm2_img512/scripts'
DEADLINE = '2026-12-10T10:30:00'
LOGS = SEARCH / 'logs'
EWALL = 15
NEW = {'c3rbfbank': ('--objective mmd_rbf --gen-bank 20', 44), 'c5cfg': ('--objective mmd --cfg-ctl', 39)}
FREEEND = {(4, 123): '5354477', (4, 124): '5354482', (6, 123): '5354492', (6, 124): '5354497'}


def sbatch(log, name, minutes, cmd, dep=None, gpu=True):
    args = ['sbatch', '--parsable', '-A', 'fheide', '--nice=0', f'--deadline={DEADLINE}', f'--time={int(minutes)}', f'--job-name={name}', f'--output={log}', f'--error={log}']
    args += ['--gres=gpu:1', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4'] if gpu else ['--mem=8G', '--cpus-per-task=1']
    if dep:
        args += [f'--dependency={dep}', '--kill-on-invalid-dep=yes']
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def val10k(control, dep=None):
    out = X / 'feats' / 'val10k' / f'ours_{control}_shard0.npz'
    return sbatch(LOGS / f'{control}_val10k.log', f'tv_{control}', EWALL,
                  f'{PY} -I {S}/oc_edm2.py shard --control {control} --shard 0 --nshards 1 --num-images 10000 --seed-start 9000000 --suffix _val10k --out {out}', f'afterok:{dep}' if dep else None)


def design_ids(path):
    return {m[1]: m[2] for m in re.finditer(r'^(\S+) design (\d+)', Path(path).read_text(), re.M)}


def main():
    lines, evs = [], []
    chk = sbatch(LOGS / 'check_c3c5.log', 'tchk_c3c5', 10, f'{PY} -I {S}/../search/scripts/check_c3c5.py')
    lines.append(f'check_c3c5 {chk} (10 min)')
    for prefix, (flags, wall) in NEW.items():
        for n in (4, 6):
            for sd in (123, 124):
                name = f'{prefix}_N{n}_s{sd}'
                d = sbatch(LOGS / f'{name}.log', f'td_{name}', wall, f'{PY} -I {S}/design_edm2.py --name {name} --method ours_{name} --n {n} {flags} --seed {sd} --budget-s 1500 --variants', f'afterok:{chk}')
                ev = [val10k(f'{name}_{t}', d) for t in ('final', 'ema')]
                evs += ev
                lines.append(f'{name} design {d} ({wall} min) val10k final/ema {" ".join(ev)} ({EWALL} min)')
    deps = {f'mmdlast_N{n}_s{sd}': None for n in (4, 6) for sd in (123, 124)}
    deps.update(design_ids(X / 'variants' / 'jobs_v6rbf.txt'))
    deps.update(design_ids(X / 'variants' / 'jobs_v7cls.txt'))
    deps.update({f'freeend_N{n}_s{sd}': j for (n, sd), j in FREEEND.items()})
    for name, d in deps.items():
        ev = [val10k(f'{name}_{t}', d) for t in ('final', 'ema')]
        evs += ev
        lines.append(f'{name} (design {d or "done"}) val10k final/ema {" ".join(ev)} ({EWALL} min)')
    rep = sbatch(LOGS / 'write_readme.log', 'trep_search', 65, f'{PY} -I {S}/../search/scripts/write_readme.py', 'afterany:' + ':'.join(evs), gpu=False)
    lines.append(f'report {rep} (CPU 65 min, afterany all val10k)')
    with open(SEARCH / 'jobs.txt', 'a') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
