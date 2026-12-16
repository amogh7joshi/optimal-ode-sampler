"""Submit E1 (full-history x 3 seeds + restricted seeds 124/125), E2 (full from the restricted optimum), their 50k evals, E3, E4 Hessian columns, E5 (+ evals) and the report.
Walls: designs/evals as submit_ours.py; analysis jobs from smoke.json (t_grad32_s, t_obj32_s measured on N4; N6 scaled by 1.4)."""
import json
import math
import subprocess
from pathlib import Path

AS = Path(__file__).resolve().parents[1]
X = AS.parent
ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I'
S = 'edm2_img512/scripts'
A = 'edm2_img512/active_set/scripts/active.py'
MAX_SHARD_MIN = 26.0
LOAD_S = 90.0


def sbatch(name, minutes, cmd, dep=None, xf=False):
    log = AS / 'logs' / f'{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--gres=gpu:1', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}',
            f'--job-name={name}', f'--output={log}', f'--error={log}', '--kill-on-invalid-dep=yes']
    if dep:
        args.append(f'--dependency={dep}')
    env = 'export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True' + (' XFORMERS_DISABLED=1' if xf else '')
    args += ['--wrap', f'cd {ROOT} && {env} && {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def wall(sec):
    return math.ceil(1.3 * sec / 60 + 2)


def evals(name, nfe, dep, t):
    per1k = nfe * t['guided_call_s_per_1k_imgs'] + t['decode_s_per_1k'] + 5
    total_min = 50 * per1k / 60
    k = max(1, math.ceil(total_min / MAX_SHARD_MIN))
    while 50000 % k:
        k += 1
    ew = math.ceil(1.3 * (total_min / k + 0.75) + 2)
    return [sbatch(f'as_eval_{name}_s{i}', ew, f'{PY} {S}/oc_edm2.py shard --control {name} --shard {i} --nshards {k} --out {X}/feats/{name}_shard{i}.npz', f'afterok:{dep}')
            for i in range(k)]


def main():
    t = json.load(open(X / 'logs' / 'ours_sanity.json'))
    sm = json.load(open(AS / 'smoke.json'))
    jobs, lines = [], []
    for n in (4, 6):
        over_min = (60 + 1.256 * (n * t['guided_call_s_per_1k_imgs'] + t['decode_s_per_1k'] + 10) + 2 * 60) / 60
        dw = math.ceil(1.3 * (1500 / 60 + over_min) + 2)
        designs = [(f'as_full_N{n}_s{s}', f'--family full --seed {s}') for s in (123, 124, 125)] + [(f'as_r3_N{n}_s{s}', f'--seed {s}') for s in (124, 125)]
        designs.append((f'as_full_init_N{n}', f'--family full --seed 123 --init ctl:mmd_N{n}'))
        for name, flags in designs:
            d = sbatch(name, dw, f'{PY} {S}/design_edm2.py --name {name} --method {name} --n {n} --objective mmd {flags} --log-time --budget-s 1500')
            sh = evals(name, n, d, t)
            jobs += [d] + sh
            lines.append(f'{name}: design {d} ({dw} min) evals {" ".join(sh)}')
        sc = 1.0 if n == 4 else 1.4
        tg, to = 8 * sm['t_grad32_s'] * sc, 8 * sm['t_obj32_s'] * sc
        e3 = sbatch(f'as_e3_N{n}', wall(LOAD_S + 2.3 * tg + 14 * to + (240 if n == 4 else 0)), f'{PY} {A} e3 --n {n}', xf=True)
        d = n - 1 + n * (n - 1) // 2
        k = max(1, int(((38 / 1.3) * 60 - LOAD_S) // (2 * tg)))
        hc = [sbatch(f'as_hcols_N{n}_{i}', wall(LOAD_S + 2 * tg * len(range(i, min(i + k, d)))), f'{PY} {A} hcols --n {n} --cols {",".join(map(str, range(i, min(i + k, d))))}', xf=True)
              for i in range(0, d, k)]
        e5 = sbatch(f'as_e5_N{n}', wall(LOAD_S + 1500 + 3 * tg + 3 * 120), f'{PY} {A} e5 --n {n}', 'afterok:' + ':'.join([e3] + hc), xf=True)
        e5ev = evals(f'as_e5_N{n}', n, e5, t)
        jobs += [e3] + hc + [e5] + e5ev
        lines.append(f'N{n}: e3 {e3} hcols {" ".join(hc)} ({k} cols/job, t_grad256~{tg:.0f}s) e5 {e5} evals {" ".join(e5ev)}')
    rep = sbatch('as_report', 15, f'{PY} {A} report', 'afterany:' + ':'.join(jobs))
    jobs.append(rep)
    lines.append(f'report {rep}')
    print('\n'.join(lines))
    print(' '.join(jobs))
    (AS / 'logs' / 'jobs.txt').write_text('\n'.join(lines) + '\n' + ' '.join(jobs) + '\n')


if __name__ == '__main__':
    main()
