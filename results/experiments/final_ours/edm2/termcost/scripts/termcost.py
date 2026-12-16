"""Terminal-cost ablation on EDM2-S 512, recipe B: {mmd_patch, paired MSE to the Heun teacher latents of the calib noises} x {free a_N, fixed a_N=0.002}. CLI: check | submit | heldout | table."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

T = Path(__file__).resolve().parents[1]
FE = T.parent
sys.path.insert(0, str(FE / 'scripts'))
import final_edm2 as fe  # noqa: E402

st = fe.st
CTL, RES = T / 'controls', T / 'results.jsonl'
ME = 'final_ours/edm2/termcost/scripts/termcost.py'
NS, SEEDS = (4, 6), (123, 124, 125)
CELLS = dict(mmdfix=('mmd_patch', 0.002), msefree=('mse', None), msefix=('mse', 0.002))


def sbatch(name, minutes, cmd, dep=None, gpu=True):
    log = T / 'logs' / f'{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}', '--nice=0', f'--job-name={name}',
            f'--output={log}', f'--error={log}', '--kill-on-invalid-dep=yes'] + (['--gres=gpu:1'] if gpu else [])
    if dep:
        args.append(f'--dependency={dep}')
    args += ['--wrap', f'cd {fe.ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && {cmd}']
    return fe.subprocess.run(args, check=True, capture_output=True, text=True, env={k: v for k, v in fe.os.environ.items() if not k.startswith('SLURM_') or k == 'SLURM_CONF'}).stdout.strip()


class Fx:
    def __init__(self, a, B, tau):
        self.a, self.B, self.tau = a, B, tau

    def rollout(self, ctx, noise, labels):
        return st.tab_rollout(ctx['net'], ctx['gnet'], ctx['w'], noise, labels, self.a, self.B, self.tau)


def name_of(c, n, s):
    return f'tc_{c}_N{n}_s{s}'


def check():
    """Init per cell vs FINAL B init (free a_N, A4no2): tableau maxabs and rollout rel L2 on 16 calib noises; a_N init; teacher-target identity; mse grad finite."""
    ctx = st.oc.load_ctx(st.DEV)
    cal = st.de.load_split(ctx, str(st.oc.REFS), 'calib')
    noise, labels = cal[0][:16], cal[1][:16]
    res = dict(SIGMA_MIN=st.SMIN, calib_ref_shape=list(cal[2].shape), refs_dir=str(st.oc.REFS))
    for n in NS:
        base = st.make_arm(ctx, 'A4no2', n)
        tb = base.tableau()
        yb = st.batched(lambda z, l: base.rollout(ctx, z, l), noise, labels)
        for c, (obj, an) in CELLS.items():
            A = st.make_arm(ctx, 'A4no2', n, a_n=an)
            ta = A.tableau()
            with torch.no_grad():
                ya = st.batched(lambda z, l: A.rollout(ctx, z, l), noise, labels)
            r = dict(tableau_maxabs=max(float(np.abs(x - y).max()) for x, y in zip(ta, tb)), rollout_rel=st.rel(ya, yb), a_N=float(ta[0][-1]), n_free=A.n_free, n_free_finalB=base.n_free,
                     mse_to_teacher_init=float((ya - cal[2][:16]).pow(2).mean()))
            if obj == 'mse':
                z = A.rollout(ctx, noise[:4], labels[:4], grad=True)
                (z - cal[2][:4]).pow(2).mean().backward()
                r['grad_finite'] = all(bool(torch.isfinite(p.grad).all()) for p in A.params)
            res[f'{c}_N{n}'] = r
            print(json.dumps({f'{c}_N{n}': r}), flush=True)
    json.dump(res, open(T / 'check.json', 'w'), indent=1)


def submit():
    lines, ds, es = [], [], []
    ck = sbatch('tc_check', 10, f'{fe.PY} {ME} check')
    lines.append(f'check (report only, no gate) {ck}')
    for c, (obj, an) in CELLS.items():
        for n in NS:
            for s in SEEDS:
                nm = name_of(c, n, s)
                extra = f' --a-n {an}' if an is not None else ''
                d = sbatch(nm, 42, f'{fe.PY} {fe.STRUCT} design --arm A4no2 --n {n} --seed {s} --objective {obj}{extra} --variants --name {nm} --ctl-dir {CTL}')
                sh = [sbatch(f'{nm}_ema_50k{i}', fe.eval_walls(n)[1], fe.shard_cmd(f'{nm}_ema', i, 2, 50000, 0, '_50k').replace(str(fe.CTL), str(CTL)).replace(str(fe.RES), str(RES)), f'afterok:{d}') for i in range(2)]
                ds.append(d)
                es += sh
                lines.append(f'{nm}: design {d} ema_50k {" ".join(sh)}')
    h = sbatch('tc_heldout', 30, f'{fe.PY} {ME} heldout', 'afterany:' + ':'.join(ds))
    tb = sbatch('tc_table', 10, f'{fe.PY} {ME} table', 'afterany:' + ':'.join(es + [h]), gpu=False)
    lines += [f'heldout {h}', f'table {tb}']
    (T / 'jobs.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def heldout():
    ctx = st.oc.load_ctx(st.DEV)
    test = st.de.load_split(ctx, str(st.oc.REFS), 'test')
    bank = st.de.patch_bank(ctx, str(st.oc.REFS))
    out = {}
    for c in CELLS:
        for n in NS:
            for s in SEEDS:
                f = CTL / f'{name_of(c, n, s)}_ema.json'
                if not f.exists():
                    continue
                p = json.load(open(f))
                a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device=st.DEV) for k in ('a', 'B', 'tau'))
                J = st.evaluate(ctx, Fx(a, B, tau), test, bank, [], patch=True)['mmd']
                out[f'{p["method"]}_50k'] = dict(heldout_J=J, objective='mmd_patch', cell=c, n=n, seed=s, variant='ema', n_test=len(test[0]))
                print(c, n, s, J, flush=True)
    json.dump(out, open(T / 'heldout_J.json', 'w'), indent=1)


def table():
    rows = {}
    for f in (FE / 'results.jsonl', RES):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                rows[r['method']] = r
    hj = {**json.load(open(FE / 'heldout_J.json')), **(json.load(open(T / 'heldout_J.json')) if (T / 'heldout_J.json').exists() else {})}
    cells = {'B free + mmd_patch (FINAL B)': 'finB', 'mmd_patch + fixed a_N=0.002': 'tc_mmdfix', 'MSE + free': 'tc_msefree', 'MSE + fixed a_N=0.002': 'tc_msefix'}
    ms = lambda v: f'{np.mean(v):.3f} +- {np.std(v):.3f} (n={len(v)})' if v else '-'
    L = ['| N | cell | FID-50k ema | FD-DINOv2-50k ema | held-out J (mmd_patch, x1e-4) | sigma_N | iters reached | final a_N (ema control) |', '|---|---|---|---|---|---|---|---|']
    for n in NS:
        for lab, pre in cells.items():
            rs = [rows.get(f'ours_{pre}_N{n}_s{s}_ema_50k' if pre == 'finB' else f'ours_{pre}_N{n}_s{s}_ema_50k') for s in SEEDS]
            rs = [r for r in rs if r]
            js = [hj[k]['heldout_J'] * 1e4 for s in SEEDS for k in (f'ours_{pre}_N{n}_s{s}_ema_50k',) if k in hj]
            cd = FE / 'controls' if pre == 'finB' else CTL
            its = [json.load(open(cd / f'{pre}_N{n}_s{s}.json'))['iters'] for s in SEEDS if (cd / f'{pre}_N{n}_s{s}.json').exists()]
            aNs = [json.load(open(cd / f'{pre}_N{n}_s{s}_ema.json'))['a'][-1] for s in SEEDS if (cd / f'{pre}_N{n}_s{s}_ema.json').exists()]
            L.append(f'| {n} | {lab} | {ms([r["fid"] for r in rs])} | {ms([r["fd_dinov2"] for r in rs])} | {ms(js)} | {ms([r["sigma_N"] for r in rs])} | {ms(its)} | {ms(aNs)} |')
    L += ['', '| N | cell | seed | FID-50k ema | FD-DINOv2-50k ema | held-out J (mmd_patch, x1e-4) | iters reached | final a_N (ema control) |', '|---|---|---|---|---|---|---|---|']
    for n in NS:
        for lab, pre in cells.items():
            cd = FE / 'controls' if pre == 'finB' else CTL
            for s in SEEDS:
                r, k = rows.get(f'ours_{pre}_N{n}_s{s}_ema_50k'), f'ours_{pre}_N{n}_s{s}_ema_50k'
                pj, pe = cd / f'{pre}_N{n}_s{s}.json', cd / f'{pre}_N{n}_s{s}_ema.json'
                L.append(f"| {n} | {lab} | {s} | {r['fid']:.3f} | {r['fd_dinov2']:.3f} | " if r else f'| {n} | {lab} | {s} | - | - | ')
                L[-1] += (f"{hj[k]['heldout_J'] * 1e4:.3f}" if k in hj else '-') + ' | ' + (str(json.load(open(pj))['iters']) if pj.exists() else '-') + ' | ' + (f"{json.load(open(pe))['a'][-1]:.5f}" if pe.exists() else '-') + ' |'
    (T / 'table.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['check', 'submit', 'heldout', 'table'])
    dict(check=check, submit=submit, heldout=heldout, table=table)[pa.parse_args().cmd]()
