"""E7 control transfer: FINAL B EMA controls of one flow model (same tableau, same latent space, cfg 1.375) run on the other. Reuses final_flow.gen / merge_dino / score with ff.OUT[target] pointed at a run dir holding a copy of the source control (defaults untouched).
CLI: gen --target sit|fdcn --n N --seed S --shards 0,1 [--dino] | score | submit."""
import argparse
import json
import shutil
import sys
from pathlib import Path

R = '.'
sys.path.insert(0, f'{R}/sit_xl2/final_ours/scripts')
import final_flow as ff  # noqa: E402

E7 = Path(ff.ROOT) / R / 'final_ours' / 'analysis' / 'E7'
SRC = dict(sit='fdcn', fdcn='sit')
NS, SEEDS = (4, 6), ff.SEEDS
ORIG = dict(sit=Path(ff.ROOT) / R / 'final_ours' / 'sit', fdcn=Path(ff.ROOT) / R / 'final_ours' / 'flowdcn')
SELF = f'{R}/final_ours/analysis/E7/scripts/e7_transfer.py'


def run_dir(target):
    d = E7 / 'runs' / f'{target}_from_{SRC[target]}'
    for sub in ('controls', 'feats_adm', 'feats_dino'):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def gen(target, n, seed, shards, dino):
    d = run_dir(target)
    ctl = f'B_N{n}_s{seed}_ema'
    shutil.copy(ORIG[SRC[target]] / 'controls' / f'{ctl}.json', d / 'controls' / f'{ctl}.json')
    ff.OUT[target] = d
    ff.gen(target, ctl, 'eval', shards, dino)


def score():
    res = {}
    for target in ('sit', 'fdcn'):
        d = run_dir(target)
        ff.OUT[target] = d
        ff.merge_dino(target)
        ff.score(target, 'B')
        fid, fd = json.load(open(d / 'results_50k.json')), json.load(open(d / 'results_50k_dino.json'))
        own_fid, own_fd = json.load(open(ORIG[target] / 'results_50k.json')), json.load(open(ORIG[target] / 'results_50k_dino.json'))
        for n in NS:
            for s in SEEDS:
                k = f'B_N{n}_s{s}_ema'
                res[f'{target}_from_{SRC[target]}_{k}'] = dict(target=target, source=SRC[target], n=n, seed=s, transfer_fid=fid.get(k, {}).get('fid'), transfer_fd_dinov2=fd.get(k, {}).get('fd_dinov2'),
                                                              own_fid=own_fid.get(k, {}).get('fid'), own_fd_dinov2=own_fd.get(k, {}).get('fd_dinov2'))
    json.dump(res, open(E7 / 'results.json', 'w'), indent=1)
    f = lambda v: 'pending' if v is None else f'{v:.3f}'
    lines = ['# E7 control transfer (FINAL B EMA controls, cfg 1.375, FID-50k ADM + FD-DINOv2-50k, standard eval seeds)', '| target model | controls from | N | seed | transfer FID | own FID | transfer FD-DINOv2 | own FD-DINOv2 |', '|---|---|---|---|---|---|---|---|']
    lines += [f"| {v['target']} | {v['source']} | {v['n']} | {v['seed']} | {f(v['transfer_fid'])} | {f(v['own_fid'])} | {f(v['transfer_fd_dinov2'])} | {f(v['own_fd_dinov2'])} |" for v in res.values()]
    lines += ['', 'Per-run feats/results: runs/<target>_from_<source>/ (results_50k.json, results_50k_dino.json, feats_adm, feats_dino, README.md). EDM2 transfer: see notes in the final report (no other EDM2 net cached).']
    (E7 / 'README.md').write_text('\n'.join(lines) + '\n')


def submit():
    jobs, ids = {}, []
    for target in ('sit', 'fdcn'):
        run_dir(target)
        for n in NS:
            for s in SEEDS:
                for sh in ('0,1', '2,3', '4'):
                    k = len(sh.split(','))
                    for dino in (False, True):
                        ff.OUT['sit'] = ff.OUT['fdcn'] = E7
                        name = f'e7_{target}_from_{SRC[target]}_N{n}_s{s}_{"dino" if dino else "adm"}_{sh.replace(",", "")}'
                        jid = ff.sbatch(target, name, ff.gen_wall(target, n, k), f'gen --target {target} --n {n} --seed {s} --shards {sh}' + (' --dino' if dino else ''), 0, script=SELF)
                        ids.append(jid)
                        jobs[name] = jid
    ff.OUT['sit'] = ff.OUT['fdcn'] = E7
    jobs['score'] = ff.sbatch('sit', 'e7_score', 65, 'score', 0, 'afterany:' + ':'.join(ids), gpu=False, script=SELF)
    json.dump(jobs, open(E7 / 'jobs.json', 'w'), indent=1)
    print(len(ids), 'gen jobs; score', jobs['score'], flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['gen', 'score', 'submit'])
    pa.add_argument('--target', choices=['sit', 'fdcn'])
    pa.add_argument('--n', type=int)
    pa.add_argument('--seed', type=int)
    pa.add_argument('--shards', default='0')
    pa.add_argument('--dino', action='store_true')
    a = pa.parse_args()
    if a.cmd == 'gen':
        gen(a.target, a.n, a.seed, [int(x) for x in a.shards.split(',')], a.dino)
    elif a.cmd == 'score':
        score()
    else:
        submit()


if __name__ == '__main__':
    main()
