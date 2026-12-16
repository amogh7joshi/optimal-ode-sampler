"""Section R: free-endpoint verification. EDM2 + SiT free-end designs and evals, EDM2 fixed late endpoint (eval only), classical sigma_min 0.035 (eval only), then the report job."""
import json
import math
import subprocess
from pathlib import Path

PMP = Path(__file__).resolve().parents[1]
X = PMP.parent
OC = X.parent
ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python'
S = 'edm2_img512/scripts'
R = 'sit_xl2'
DEADLINE = '2026-12-10T15:30:00'
SEEDS = [123, 124, 125]
SIT_SEEDS = [('', 123, 'refs_calib.pt'), ('sd2_', 124, 'refs_calib_off10.pt'), ('sd3_', 125, 'refs_calib_off20.pt')]
LOGS = PMP / 'logs'


def sbatch(log, name, minutes, cmd, dep=None, gpu=True, mem=32, envs=''):
    h, m = divmod(int(minutes), 60)
    args = ['sbatch', '--parsable', '-A', 'fheide', f'--mem={mem}G', '--cpus-per-task=8', f'--time={h:02d}:{m:02d}:00', f'--deadline={DEADLINE}',
            f'--job-name={name}', f'--output={log}', f'--error={log}']
    if gpu:
        args += ['--gres=gpu:1', '--exclude=tiger-g06c1g4']
    if dep:
        args.append(f'--dependency={dep}')
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 {envs} && {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def edm2_eval(name, ewall, dep=None):
    return [sbatch(LOGS / f'{name}_eval{i}.log', f'fe_{name}_{i}', ewall, f'{PY} -I {S}/oc_edm2.py shard --control {name} --shard {i} --nshards 2 --out {X}/feats/ours_{name}_shard{i}.npz', dep and f'afterok:{dep}') for i in range(2)]


def make_end035(name):
    p = json.load(open(X / 'controls' / f'{name}_final.json'))
    sig = p['sigmas']
    sig[-1] = 0.035
    new = f'{name}_end035'
    p.update(name=new, method=f"{p['method'].removesuffix('_final')}_end035", variant='end035', sigmas=sig)
    json.dump(p, open(X / 'controls' / f'{new}.json', 'w'), indent=1)
    return new


def main():
    t = json.load(open(X / 'logs' / 'ours_sanity.json'))
    call, dec = t['guided_call_s_per_1k_imgs'], t['decode_s_per_1k']
    lines, final_jobs = [], []
    for n in (4, 6):
        ewall = math.ceil(1.3 * (50 * (n * call + dec + 5) / 60 / 2 + 0.75) + 2)
        for sd in SEEDS:
            name = f'freeend_N{n}_s{sd}'
            d = sbatch(LOGS / f'{name}.log', f'fd_{name}', 39, f'{PY} -I {S}/design_edm2.py --name {name} --method ours_{name} --n {n} --objective mmd --seed {sd} --budget-s 1500 --variants --free-end')
            ev = edm2_eval(f'{name}_final', ewall, d)
            lines.append(f'EDM2 {name} design {d} (39 min) eval {" ".join(ev)} ({ewall} min each)')
            final_jobs += ev
            e35 = make_end035(f'mmdlast_N{n}_s{sd}')
            ev = edm2_eval(e35, ewall)
            lines.append(f'EDM2 {e35} eval {" ".join(ev)} ({ewall} min each)')
            final_jobs += ev
    for arm in ('dpmpp3m_poly7', 'unipc3_poly7'):
        for n in (4, 6):
            wall = int((1.3 * (25 * (29 + 1.76 * n) + 14) + 120) / 60) + 1
            feats = [f'{X}/feats/{arm}_n{n}_smin035_s{i}.npz' for i in range(2)]
            sh = [sbatch(LOGS / f'{arm}_n{n}_smin035_s{i}.log', f'fs_{arm}_{n}_{i}', wall, f'{PY} -I {S}/solvers_edm2.py shard --arm {arm} --nfe {n} --shard {i} --nshards 2 --sigma-min 0.035 --out {feats[i]}') for i in range(2)]
            mg = sbatch(LOGS / f'{arm}_n{n}_smin035_merge.log', f'fm_{arm}_{n}', 65, f'{PY} -I {S}/solvers_edm2.py merge --arm {arm} --nfe {n} --sigma-min 0.035 --feats {" ".join(feats)}', 'afterok:' + ':'.join(sh), gpu=False, mem=24)
            lines.append(f'classical {arm} N{n} sigma_min 0.035 shards {" ".join(sh)} ({wall} min each) merge {mg}')
            final_jobs.append(mg)
    gen = []
    for n in (4, 6):
        wall = int((1.3 * (465 + 27 * (n - 3)) + 120 + 59) / 60)
        for pre, sd, calib in SIT_SEEDS:
            name = f'g1375c4_s_freeend_{pre}N{n}'
            d = sbatch(LOGS / f'{name}.log', f'fd_{name}', 36, f'{PY} -u {R}/controlled/scripts/design2.py --name {name} --n {n} --init euler --objective mmd --bank teacher --budget-s 1800 --seed {sd} --calib {calib} --variants --free-end', mem=64, envs='SIT_GUIDANCE=g1375c4')
            g = [sbatch(LOGS / f'{name}_final_gen{s}.log', f'fg_{name}_{s}', wall, f'{PY} -u {R}/bench/scripts/gen_arm.py --arm ctl_{name}_final --cfg 1.375 --cfg-all-channels --shard {s} --adm', f'afterok:{d}', mem=64, envs='SIT_GUIDANCE=g1375c4') for s in range(5)]
            lines.append(f'SiT {name} seed {sd} design {d} (36 min) gen {" ".join(g)} ({wall} min each)')
            gen += g
    sc = sbatch(LOGS / 'sit_score_freeend.log', 'fs_sit', 180, f'{PY} -I {R}/grid/dss/scripts/score_sit_grid.py g1375c4_s_freeend', 'afterok:' + ':'.join(gen), gpu=False, mem=64)
    lines.append(f'SiT ADM scoring {sc} (CPU 180 min, afterok all gens)')
    rep = sbatch(LOGS / 'report.log', 'fe_report', 65, f'{PY} -I {PMP}/scripts/write_report.py', 'afterany:' + ':'.join(final_jobs + [sc]), gpu=False, mem=16)
    lines.append(f'report {rep} (CPU 65 min, afterany all)')
    (PMP / 'jobs_free_end.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
