"""Section U submissions (items 1,2,3,5,6,7) + finite-gradient check jobs gating the new objectives. Writes ../jobs.txt."""
import json
import math
import subprocess
from pathlib import Path

A = Path(__file__).resolve().parents[1]
X = A.parent
ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python'
R = '.'
S = f'{R}/edm2_img512/scripts'
AS = f'{R}/edm2_img512/amogh_list/scripts'
SIT, FD = f'{R}/sit_xl2', f'{R}/flowdcn'
PP = f'PYTHONPATH={SIT}/scripts:{SIT}/bench/scripts:{SIT}/protocol_audit/scripts'
SEEDS = [123, 124, 125]
SIT_SEEDS = [('', 123, 'refs_calib.pt'), ('sd2_', 124, 'refs_calib_off10.pt'), ('sd3_', 125, 'refs_calib_off20.pt')]
PAIR = {3: 26, 4: 28, 5: 30, 6: 32}
ONE = {3: 14, 4: 15, 5: 16, 6: 17}
LINES = {}


def sbatch(log, name, minutes, cmd, nice, dep=None, envs=''):
    args = ['sbatch', '--parsable', '-A', 'fheide', '--deadline=2026-12-10T10:30:00', f'--nice={nice}', '--gres=gpu:1', '--mem=64G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}',
            f'--job-name={name}', f'--output={log}', f'--error={log}']
    if dep:
        args.append(f'--dependency=afterok:{dep}')
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 {envs} && {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def log_of(name):
    return A / 'logs' / f'{name}.log'


def edm2(item, name, nfe, sd, objective, nice, dep=None):
    t = json.load(open(X / 'logs' / 'ours_sanity.json'))
    call, dec = t['guided_call_s_per_1k_imgs'], t['decode_s_per_1k']
    d = sbatch(log_of(name), f'el_{name}', 39, f'{PY} -I {S}/design_edm2.py --name {name} --method ours_{name} --n {nfe} --objective {objective} --seed {sd} --budget-s 1500 --variants', nice, dep)
    ewall = math.ceil(1.3 * (50 * (nfe * call + dec + 5) / 60 / 2 + 0.75) + 2)
    ev = [sbatch(log_of(f'{name}_{v}_eval{i}'), f'elv_{name}_{v}_{i}', ewall, f'{PY} -I {S}/oc_edm2.py shard --control {name}_{v} --shard {i} --nshards 2 --out {X}/feats/ours_{name}_{v}_shard{i}.npz', nice, d) for v in ('final', 'ema') for i in range(2)]
    LINES.setdefault(item, []).append(f'{name} design {d} eval {" ".join(ev)} (walls 39 / {ewall} min)')
    return d


def sit(chk):
    for n in (3, 4, 5, 6):
        for pre, sd, calib in SIT_SEEDS:
            name = f'g1375c4_s_rbf_{pre}N{n}'
            d = sbatch(log_of(name), f'd_{name}', 36, f'{PY} -u {SIT}/controlled/scripts/design2.py --name {name} --n {n} --init euler --objective mmd_rbf --bank teacher --budget-s 1800 --seed {sd} --calib {calib} --variants', 20, chk, 'SIT_GUIDANCE=g1375c4')
            wall = int((1.3 * (465 + 27 * (n - 3)) + 120 + 59) / 60)
            ev = [sbatch(log_of(f'g_{name}_{v}_{s}'), f'g_{name}_{v}_{s}', wall, f'{PY} -u {SIT}/bench/scripts/gen_arm.py --arm ctl_{name}_{v} --cfg 1.375 --cfg-all-channels --shard {s} --adm', 20, d, 'SIT_GUIDANCE=g1375c4') for v in ('final', 'ema') for s in range(5)]
            LINES.setdefault(2, []).append(f'{name} seed {sd} design {d} (36 min) eval {" ".join(ev)} ({wall} min each)')


def fdcn(chk):
    for n in (3, 4, 5, 6):
        for pre, sd in [('', 123), ('sd2_', 124), ('sd3_', 125)]:
            name = f'fdcn_rbf_{pre}N{n}'
            d = sbatch(log_of(name), f'd_{name}', 36, f'{PY} -u {FD}/scripts/design_fdcn.py --name {name} --n {n} --objective mmd_rbf --budget-s 1440 --seed {sd} --variants', 40, chk, PP)
            ev = []
            for v in ('final', 'ema'):
                G = f'{PY} -u {FD}/scripts/gen_arm_fdcn.py --adm --arm ctl_{name}_{v}'
                ev += [sbatch(log_of(f'g_{name}_{v}_01'), f'g_{name}_{v}_01', PAIR[n], f'{G} --shard 0 && {G} --shard 1', 40, d, PP), sbatch(log_of(f'g_{name}_{v}_23'), f'g_{name}_{v}_23', PAIR[n], f'{G} --shard 2 && {G} --shard 3', 40, d, PP),
                       sbatch(log_of(f'g_{name}_{v}_4'), f'g_{name}_{v}_4', ONE[n], f'{G} --shard 4', 40, d, PP)]
            LINES.setdefault(3, []).append(f'{name} seed {sd} design {d} (36 min) eval {" ".join(ev)} ({PAIR[n]}/{PAIR[n]}/{ONE[n]} min per variant)')


def main():
    chk = {k: sbatch(log_of(f'check_{k}'), f'chk_{k}', 10, cmd, 20, envs=e) for k, cmd, e in (('sit', f'{PY} -I {AS}/check_sit.py sit', ''), ('fdcn', f'{PY} -I {AS}/check_sit.py fdcn', PP), ('dino_rbf', f'{PY} -I {AS}/check_dino_rbf.py', ''))}
    LINES[0] = [f'check jobs (finite-gradient gates; designs of items 2/3/6 are afterok on them): {chk}']
    for sd in SEEDS:
        for n in (3, 5):
            edm2(1, f'v6rbf_N{n}_s{sd}', n, sd, 'mmd_rbf', 20)
    for n in (4, 6):
        edm2(1, f'v6rbf_N{n}_s125', n, 125, 'mmd_rbf', 20)
    sit(chk['sit'])
    fdcn(chk['fdcn'])
    for sd in SEEDS:
        for n in (3, 4, 5, 6):
            edm2(5, f'msek_N{n}_s{sd}', n, sd, 'mse', 20)
    for n in (4, 6):
        edm2(6, f'dinorbf_N{n}_s123', n, 123, 'dino_rbf', 20, chk['dino_rbf'])
    v6 = {4: '5355865', 6: '5355875'}
    for n in (4, 6):
        j = sbatch(log_of(f'g56_N{n}'), f'g56_N{n}', 40, f'{PY} -I {AS}/g5_g6.py g5 --n {n} && {PY} -I {AS}/g5_g6.py g6 --n {n}', 20, v6[n])
        LINES.setdefault(7, []).append(f'G5+G6 N{n} job {j} afterok V6 design {v6[n]} (40 min)')
    txt = '\n'.join(f'## item {k}\n' + '\n'.join(v) for k, v in sorted(LINES.items())) + '\n'
    (A / 'jobs.txt').write_text(txt)
    print(txt)


if __name__ == '__main__':
    main()
