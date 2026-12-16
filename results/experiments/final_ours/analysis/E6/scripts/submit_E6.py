"""Submit E6 (which control matters): EDM2 + SiT, N4, seeds 123-125, arms a/b/c; arm d = termcost mmdfix reused. CLI: submit."""
import json
import os
import subprocess
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1]
OC = A.parents[2]
os.environ['FF_OUT_DIR'] = str(A / 'sit')
sys.path.insert(0, str(OC / 'sit_xl2' / 'final_ours' / 'scripts'))
sys.path.insert(0, str(OC / 'final_ours' / 'edm2' / 'scripts'))
import final_flow as ff  # noqa: E402
import final_edm2 as fe  # noqa: E402

ME = str(Path(__file__).relative_to(fe.ROOT))
STRUCT, PY = fe.STRUCT, fe.PY
E_CTL, E_RES = A / 'edm2' / 'controls', A / 'edm2' / 'results.jsonl'
ARMS = ('E6a', 'E6b', 'E6c')
SEEDS = (123, 124, 125)
SH = ('0,1', '2,3', '4')


def sbatch_e(name, minutes, cmd, dep=None, gpu=True):
    log = A / 'logs' / f'{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}', '--nice=0', f'--job-name=E6_{name}',
            f'--output={log}', f'--error={log}', '--kill-on-invalid-dep=yes'] + (['--gres=gpu:1'] if gpu else [])
    if dep:
        args.append(f'--dependency={dep}')
    args += ['--wrap', f'cd {fe.ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def submit():
    jobs = dict(check_edm2=sbatch_e('check_edm2', 10, f'{PY} {ME.replace("submit_E6", "init_check")} edm2'), edm2={}, sit={})
    jobs['check_sit'] = ff.sbatch('sit', 'check_sit', 10, 'sit', 0, script=ME.replace('submit_E6', 'init_check'))
    ds, es = [], []
    for arm in ARMS:
        for s in SEEDS:
            nm = f'{arm}_N4_s{s}'
            d = sbatch_e(nm, 42, f'{PY} {STRUCT} design --arm {arm} --n 4 --seed {s} --objective mmd_patch --variants --name {nm} --ctl-dir {E_CTL}')
            sh = [sbatch_e(f'{nm}_ema_50k{i}', fe.eval_walls(4)[1], f'{PY} {STRUCT} shard --name {nm}_ema --shard {i} --nshards 2 --num-images 50000 --seed-start 0 --suffix _50k --ctl-dir {E_CTL} --results {E_RES}', f'afterok:{d}') for i in range(2)]
            jobs['edm2'][nm] = dict(design=d, ema_50k=sh)
            ds.append(d)
            es += sh
    h = sbatch_e('heldout_edm2', 30, f'{PY} {ME.replace("submit_E6", "table")} heldout_edm2', 'afterany:' + ':'.join(ds))
    jobs['edm2_heldout'] = h
    jobs['sit_dir'] = str(A / 'sit')
    sit_ids = []
    for arm, kw in dict(E6a='--bmode 1', E6b='--bmode 3', E6c='--freeze-grid').items():
        tds = []
        for s in SEEDS:
            c = f'B{arm}_N4_s{s}'
            d = ff.sbatch('sit', f'design_{c}', 40, f'design --model sit --cand B --n 4 --seed {s} --tag {arm} {kw}', 0)
            tds.append(d)
            jobs['sit'][c] = dict(design=d, adm=[], dino=[])
            for sh in SH:
                k = len(sh.split(','))
                w = ff.gen_wall('sit', 4, k)
                jobs['sit'][c]['adm'].append(ff.sbatch('sit', f'g50k_{c}_ema_{sh.replace(",", "")}', w, f'gen --model sit --ctl {c}_ema --split eval --shards {sh}', 0, f'afterok:{d}'))
                jobs['sit'][c]['dino'].append(ff.sbatch('sit', f'dino_{c}_ema_{sh.replace(",", "")}', w, f'gen --model sit --ctl {c}_ema --split eval --shards {sh} --dino', 0, f'afterok:{d}'))
        jobs['sit'][f'heldout_{arm}'] = ff.sbatch('sit', f'heldoutJ_{arm}', 60, f'--model sit --cand B --tag {arm} --ns 4 --variants ema', 0, 'afterok:' + ':'.join(tds), script=f'{ff.R}/sit_xl2/final_ours/scripts/heldout_J.py')
        sit_ids += tds
    allsit = [j for v in jobs['sit'].values() if isinstance(v, dict) for j in v['adm'] + v['dino']] + [v for k, v in jobs['sit'].items() if k.startswith('heldout_')]
    jobs['table'] = ff.sbatch('sit', 'table', 65, 'table', 0, 'afterany:' + ':'.join(allsit + es + [h]), gpu=False, script=str(A / 'scripts' / 'table.py'))
    json.dump(jobs, open(A / 'jobs.json', 'w'), indent=1)
    print(json.dumps(jobs))


if __name__ == '__main__':
    submit()
