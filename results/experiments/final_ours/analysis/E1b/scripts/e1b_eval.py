"""FID-50k + FD-DINOv2-50k of the E1b rerun endpoints (final, ema), same protocol as the FINAL B rows: EDM2 guid-fid seeds 0-49999 via structure.py shard; SiT cfg 1.375 all-channel make_pairs(20, 50000, balanced) via final_flow gen (ADM + DINO).
CLI: submit | report."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
R = '.'
E1B = Path(ROOT) / R / 'final_ours' / 'analysis' / 'E1b'
os.environ['FF_OUT_DIR'] = str(E1B / 'sit')
sys.path.insert(0, f'{ROOT}/{R}/sit_xl2/final_ours/scripts')
import final_flow as ff  # noqa: E402

PY = ff.PY
STRUCT = f'{R}/edm2_img512/structure/scripts/structure.py'
ME = f'{R}/final_ours/analysis/E1b/scripts/e1b_eval.py'
SUFFIX = '_e1b50k'
VARIANTS = ('final', 'ema')


def submit():
    ids, jobs = [], {}
    (E1B / 'edm2' / 'logs').mkdir(parents=True, exist_ok=True)
    (E1B / 'sit' / 'logs').mkdir(parents=True, exist_ok=True)
    for v in VARIANTS:
        ctl = f'finB_N4_s123_{v}'
        for i in range(2):
            name = f'e1b_edm2_{v}_50k{i}'
            log = E1B / 'edm2' / 'logs' / f'{name}.log'
            cmd = f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && {PY} {STRUCT} shard --name {ctl} --shard {i} --nshards 2 --num-images 50000 --seed-start 0 --suffix {SUFFIX} --ctl-dir {E1B / "edm2" / "controls"} --results {E1B / "edm2" / "results.jsonl"}'
            jid = subprocess.run(['sbatch', '--parsable', '-A', 'fheide', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', '--time=70', '--nice=0', '--gres=gpu:1',
                                  f'--job-name={name}', f'--output={log}', f'--error={log}', '--wrap', cmd], check=True, capture_output=True, text=True).stdout.strip()
            ids.append(jid)
            jobs[name] = jid
        for sh in ('0,1', '2,3', '4'):
            for dino in (False, True):
                name = f'e1b_g50k_B_N4_s123_{v}_{"dino" if dino else "adm"}_{sh.replace(",", "")}'
                jid = ff.sbatch('sit', name, ff.gen_wall('sit', 4, len(sh.split(','))), f'gen --model sit --ctl B_N4_s123_{v} --split eval --shards {sh}' + (' --dino' if dino else ''), 0)
                ids.append(jid)
                jobs[name] = jid
    jobs['report'] = ff.sbatch('sit', 'e1b_eval_report', 65, 'report', 0, 'afterany:' + ':'.join(ids), gpu=False, script=ME)
    json.dump(jobs, open(E1B / 'jobs_eval50k.json', 'w'), indent=1)
    print(json.dumps(jobs), flush=True)


def report():
    ff.merge_dino('sit')
    ff.score('sit', 'B')
    new_fid, new_fd = (json.load(open(E1B / 'sit' / f)) for f in ('results_50k.json', 'results_50k_dino.json'))
    orig = Path(ROOT) / R / 'final_ours'
    old_fid, old_fd = (json.load(open(orig / 'sit' / f)) for f in ('results_50k.json', 'results_50k_dino.json'))
    erows = {}
    for path in (E1B / 'edm2' / 'results.jsonl', orig / 'edm2' / 'results.jsonl'):
        if path.exists():
            for line in open(path):
                r = json.loads(line)
                erows[r['method']] = r
    g = lambda d, k, m: (d.get(k) or {}).get(m)
    f = lambda x: 'missing' if x is None else f'{x:.3f}'
    L = ['# E1b rerun endpoints vs original FINAL B (N4 s123): run-to-run spread at a fixed seed', '', '| model | variant | rerun FID-50k | rerun FD-DINOv2 | original FID-50k | original FD-DINOv2 |', '|---|---|---|---|---|---|']
    for v in VARIANTS:
        rn, og = erows.get(f'ours_finB_N4_s123_{v}{SUFFIX}', {}), erows.get(f'ours_finB_N4_s123_{v}_50k', {})
        L.append(f"| edm2 | {v} | {f(rn.get('fid'))} | {f(rn.get('fd_dinov2'))} | {f(og.get('fid'))} | {f(og.get('fd_dinov2'))} |")
    for v in VARIANTS:
        k = f'B_N4_s123_{v}'
        L.append(f"| sit | {v} | {f(g(new_fid, k, 'fid'))} | {f(g(new_fd, k, 'fd_dinov2'))} | {f(g(old_fid, k, 'fid'))} | {f(g(old_fd, k, 'fd_dinov2'))} |")
    (E1B / 'eval50k.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    submit() if sys.argv[1] == 'submit' else report()
