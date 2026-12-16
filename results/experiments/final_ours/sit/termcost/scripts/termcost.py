"""Terminal-cost ablation on SiT-XL/2 recipe B: {mmd, mse-to-teacher} x {free, fixed a_N = AN0 = 1e-5}. CLI: submit | table."""
import json
import os
import sys
from pathlib import Path

T = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/final_ours/sit/termcost'
os.environ['FF_OUT_DIR'] = T
sys.path.insert(0, '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/sit_xl2/final_ours/scripts')
import numpy as np  # noqa: E402
import final_flow as ff  # noqa: E402

CELLS = {'mmdfix': ('mmd', True), 'msefree': ('mse', False), 'msefix': ('mse', True)}
NS = (4, 6)
HEAD = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/final_ours/sit'
SH = ('0,1', '2,3', '4')


def submit():
    jobs = dict(design={}, adm={}, dino={}, heldout={})
    for tag, (loss, fixed) in CELLS.items():
        for n in NS:
            for s in ff.SEEDS:
                c = f'B{tag}_N{n}_s{s}'
                d = ff.sbatch('sit', f'design_{c}', 40, f'design --model sit --cand B --n {n} --seed {s} --loss {loss} --tag {tag}' + (' --fixed-endpoint' if fixed else ''), 0)
                jobs['design'][c] = d
                jobs['adm'][c], jobs['dino'][c] = [], []
                for sh in SH:
                    k = len(sh.split(','))
                    w = ff.gen_wall('sit', n, k)
                    jobs['adm'][c].append(ff.sbatch('sit', f'g50k_{c}_ema_{sh.replace(",", "")}', w, f'gen --model sit --ctl {c}_ema --split eval --shards {sh}', 0, f'afterok:{d}'))
                    jobs['dino'][c].append(ff.sbatch('sit', f'dino_{c}_ema_{sh.replace(",", "")}', w, f'gen --model sit --ctl {c}_ema --split eval --shards {sh} --dino', 0, f'afterok:{d}'))
        ds = [v for k, v in jobs['design'].items() if k.startswith(f'B{tag}_')]
        jobs['heldout'][tag] = ff.sbatch('sit', f'heldoutJ_{tag}', 60, f'--model sit --cand B --tag {tag} --ns 4,6 --variants ema', 0, 'afterok:' + ':'.join(ds), script=f'{ff.R}/sit_xl2/final_ours/scripts/heldout_J.py')
    allgen = [j for v in list(jobs['adm'].values()) + list(jobs['dino'].values()) for j in v] + list(jobs['heldout'].values())
    jobs['score'] = ff.sbatch('sit', 'score', 65, 'termcost_score', 0, 'afterany:' + ':'.join(allgen), gpu=False, script=f'{T}/scripts/termcost.py')
    json.dump(jobs, open(f'{T}/jobs.json', 'w'), indent=1)
    print(json.dumps(jobs))


def score():
    res, jd = {}, {}
    for tag in CELLS:
        for n in NS:
            for s in ff.SEEDS:
                c = f'B{tag}_N{n}_s{s}_ema'
                files = [Path(T) / 'feats_adm' / f'{c}_eval_shard{k}.npz' for k in range(5)]
                if all(f.exists() for f in files):
                    res[c] = dict(ff.score_files(files), a_N=json.load(open(f'{T}/controls/{c}.json'))['a_N'])
    json.dump(res, open(f'{T}/results.json', 'w'), indent=1)
    ff.merge_dino('sit')
    dino = json.load(open(f'{T}/results_50k_dino.json'))
    ho = {}
    for tag in CELLS:
        p = Path(T) / f'heldout_J{tag}.json'
        if p.exists():
            ho.update(json.load(open(p)))
    base = json.load(open(f'{HEAD}/results_50k.json')), json.load(open(f'{HEAD}/results_50k_dino.json')), json.load(open(f'{HEAD}/heldout_J.json'))
    rows = ['Terminal-cost ablation, SiT-XL/2 (cfg 1.375 all-channel), recipe B, EMA iterate, mean over seeds 123/124/125.', 'Fixed endpoint a_N = 1e-5, t_N = 0.99999 (classical solvers stop at t = 1). Paired MSE = latent MSE to the dopri5 (tol 1e-5) teacher latent of the SAME calib noise and label (refs_calib*.pt "ref").', '',
            '| N | loss | endpoint | FID-50k | FD-DINOv2 | held-out J (B-MMD) | iters per seed | a_N (t_N) per seed |', '|---|---|---|---|---|---|---|---|']
    cells = [('B-MMD', 'free (FINAL B)', 'B', base)] + [({'mmdfix': 'B-MMD', 'msefree': 'paired MSE', 'msefix': 'paired MSE'}[t], 'fixed' if CELLS[t][1] else 'free', 'B' + t, None) for t in CELLS]
    for n in NS:
        for loss, ep, key, b in cells:
            f, d, h, a, it = [], [], [], [], []
            for s in ff.SEEDS:
                c = f'{key}_N{n}_s{s}_ema'
                if b:
                    r50, rd, rh = b
                    r5 = r50.get(c)
                else:
                    r5, rd, rh = res.get(c), dino, ho
                if r5:
                    f.append(r5['fid'])
                cj = Path(HEAD if b else T) / 'controls' / f'{c}.json'
                if cj.exists():
                    cd = json.load(open(cj))
                    it.append(str(cd['iters']))
                    a.append(f"{cd['a_N']:.3g} ({1 / (1 + cd['a_N']):.5f})")
                if c in rd:
                    d.append(rd[c]['fd_dinov2'])
                if c in rh:
                    h.append(rh[c]['heldout_J'])
            fmt = lambda v, p: f'{np.mean(v):.{p}f} ({len(v)})' if v else 'missing'
            rows.append(f"| {n} | {loss} | {ep} | {fmt(f, 3)} | {fmt(d, 2)} | {np.mean(h) if h else float('nan'):.3g} ({len(h)}) | {' / '.join(it)} | {' / '.join(a)} |")
    open(f'{T}/table.md', 'w').write('\n'.join(rows) + '\n')
    print('\n'.join(rows))


if __name__ == '__main__':
    {'submit': submit, 'termcost_score': score, 'table': score}[sys.argv[1]]()
