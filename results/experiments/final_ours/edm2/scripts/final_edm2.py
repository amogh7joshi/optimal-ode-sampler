"""FINAL ours on EDM2-S guid-fid: A = A4no2 tableau (c1 + c3, free endpoint a_N init 0.002), B = A with the cost on [CLS ; mean patch] (mmd_patch).
CLI: gate | submit | select | report. Selection (pre-declared): mean over seeds 123/124/125 and N3-6 of FID-10k (validation seeds 9000000-9009999) of the _ema iterate; lower wins; then FID-50k of _final and _ema for the winner."""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
OUT = Path(__file__).resolve().parents[1]
OC = OUT.parents[1]
sys.path.insert(0, str(OC / 'edm2_img512' / 'structure' / 'scripts'))
import structure as st  # noqa: E402

oc, de = st.oc, st.de
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I'
STRUCT = 'edm2_img512/structure/scripts/structure.py'
ME = 'final_ours/edm2/scripts/final_edm2.py'
CTL = OUT / 'controls'
RES = OUT / 'results.jsonl'
NS, SEEDS = (3, 4, 5, 6), (123, 124, 125)
CANDS = dict(A='mmd', B='mmd_patch')
NS_S, PRIOR_SEL = (5, 6), '5356383'
VAL_SEED, VAL_N = 9000000, 10000
DEADLINE = '2026-12-10T10:30:00'


def name_of(c, n, s):
    return f'fin{c}_N{n}_s{s}'


def sbatch(name, minutes, cmd, dep=None, gpu=True):
    log = OUT / 'logs' / f'{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}', '--nice=0',
            f'--job-name={name}', f'--output={log}', f'--error={log}', '--kill-on-invalid-dep=yes'] + (['--gres=gpu:1'] if gpu else [])
    if dep:
        args.append(f'--dependency={dep}')
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && {cmd}']
    env = {k: v for k, v in os.environ.items() if not k.startswith('SLURM_') or k == 'SLURM_CONF'}
    return subprocess.run(args, check=True, capture_output=True, text=True, env=env).stdout.strip()


def shard_cmd(ctl, i, k, num, seed_start, suffix):
    return f'{PY} {STRUCT} shard --name {ctl} --shard {i} --nshards {k} --num-images {num} --seed-start {seed_start} --suffix {suffix} --ctl-dir {CTL} --results {RES}'


def gate():
    """Init equivalence (fp32 nets, TF32 off): A4no2 initial tableau rollout == DDIM rollout (rel L2 < 1e-5), N3-6; then a 20 s A4no2 design per objective with --variants (finite grads, final/ema written)."""
    ctx = oc.load_ctx(st.DEV)
    for m in (ctx['net'], ctx['gnet']):
        m.use_fp16 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    noise, labels = oc.seed_inputs(ctx['net'], list(range(2000000, 2000032)))
    res = {}
    for n in NS:
        sig = torch.tensor(oc.rho_sigmas(n), dtype=torch.float32, device=st.DEV)
        ref = st.batched(lambda z, l: oc.rollout(ctx['net'], ctx['gnet'], ctx['w'], z, l, sig, torch.zeros(n, n, device=st.DEV)), noise, labels)
        A = st.make_arm(ctx, 'A4no2', n, torch.float64)
        a, B, tau = A.tableau()
        res[f'N{n}'] = dict(init_rel=st.rel(st.batched(lambda z, l: A.rollout(ctx, z, l), noise, labels), ref), a_N=float(a[-1]), n_free=A.n_free,
                            tableau_maxabs=max(float(np.abs(x - y).max()) for x, y in zip((a, B, tau), st.ddim_tableau(n))))
        print(json.dumps({f'N{n}': res[f'N{n}']}), flush=True)
    for m in (ctx['net'], ctx['gnet']):
        m.use_fp16 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    for c, obj in CANDS.items():
        bank = de.patch_bank(ctx, str(oc.REFS)) if obj == 'mmd_patch' else torch.load(oc.REFS / 'bank.pt')['feats'].to(st.DEV)
        A = st.make_arm(ctx, 'A4no2', 4)
        z = A.rollout(ctx, noise[:4], labels[:4], grad=True)
        oc.mmd2(ctx['feat'](z, grad=True, chunk=2, patch=obj == 'mmd_patch'), bank).backward()
        g = [p.grad for p in A.params]
        res[f'grad_{c}'] = dict(finite=all(bool(torch.isfinite(x).all()) for x in g), norms=[float(x.norm()) for x in g], dlogaN=float(g[0][-1]))
        print(json.dumps({f'grad_{c}': res[f'grad_{c}']}), flush=True)
    tmp = OUT / 'gate_tmp'
    st.design('A4no2', 3, 123, budget_s=20.0, val_every_s=10.0, objective='mmd_patch', variants=True, name='gateB', ctl_dir=tmp)
    res['variants_B'] = {v: json.load(open(tmp / f'gateB_{v}.json'))['a'] for v in ('final', 'ema')}
    for f in tmp.glob('*.json'):
        f.unlink()
    tmp.rmdir()
    ok = all(res[f'N{n}']['init_rel'] < 1e-5 for n in NS) and all(res[f'grad_{c}']['finite'] for c in CANDS)
    res['pass'] = ok
    json.dump(res, open(OUT / 'gate.json', 'w'), indent=1)
    print('GATE', 'PASS' if ok else 'FAIL', flush=True)
    if not ok:
        sys.exit(1)


def gate_s():
    """A' (A4no2s, log a_0 = log 80 + d0, d0 learned init 0) at init == A at init: tableau bit-exact, rollout rel <= 1e-6 (logged maxabs); finite gradient on log a_0 (mmd cost, N5/N6)."""
    ctx = oc.load_ctx(st.DEV)
    noise, labels = oc.seed_inputs(ctx['net'], list(range(2000000, 2000016)))
    bank = torch.load(oc.REFS / 'bank.pt')['feats'].to(st.DEV)
    res = {}
    for n in NS_S:
        A, As = st.make_arm(ctx, 'A4no2', n), st.make_arm(ctx, 'A4no2s', n)
        with torch.no_grad():
            ya, ys = st.batched(lambda z, l: A.rollout(ctx, z, l), noise, labels), st.batched(lambda z, l: As.rollout(ctx, z, l), noise, labels)
        r = dict(tableau_maxabs=max(float(np.abs(x - y).max()) for x, y in zip(A.tableau(), As.tableau())), rollout_maxabs=float((ya - ys).abs().max()), rollout_rel=st.rel(ys, ya), a0=float(As.tableau()[0][0]), n_free=As.n_free)
        oc.mmd2(ctx['feat'](As.rollout(ctx, noise[:4], labels[:4], grad=True), grad=True, chunk=2), bank).backward()
        r.update(dloga0=float(As.l0.grad), finite=all(bool(torch.isfinite(p.grad).all()) for p in As.params))
        res[f'N{n}'] = r
        print(json.dumps({f'N{n}': r}), flush=True)
    res['pass'] = all(res[f'N{n}']['tableau_maxabs'] == 0.0 and res[f'N{n}']['rollout_rel'] <= 1e-6 and res[f'N{n}']['finite'] and res[f'N{n}']['dloga0'] != 0.0 for n in NS_S)
    json.dump(res, open(OUT / 'gate_freestart.json', 'w'), indent=1)
    print('GATE', 'PASS' if res['pass'] else 'FAIL', flush=True)
    if not res['pass']:
        sys.exit(1)


def submit_s():
    g = sbatch('finAs_gate', 10, f'{PY} {ME} gate_s')
    lines, evals = [f"A' gate {g}"], []
    for n in NS_S:
        for s in SEEDS:
            nm = name_of('As', n, s)
            d = sbatch(nm, 42, f'{PY} {STRUCT} design --arm A4no2s --n {n} --seed {s} --objective mmd --variants --name {nm} --ctl-dir {CTL}', f'afterok:{g}')
            e = sbatch(f'{nm}_ema_val10k', eval_walls(n)[0], shard_cmd(f'{nm}_ema', 0, 1, VAL_N, VAL_SEED, '_val10k'), f'afterok:{d}')
            evals.append(e)
            lines.append(f'{nm}: design {d} ema_val10k {e}')
    sel = sbatch('finAs_select', 66, f'{PY} {ME} select_s', 'afterok:' + ':'.join(evals + [PRIOR_SEL]), gpu=False)
    lines.append(f"A' select (per N vs the A/B winner; submits A' 50k where A' wins) {sel}")
    with open(OUT / 'jobs.txt', 'a') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def select_s():
    fid = {r['method']: r['fid'] for r in rows()}
    prior = json.load(open(OUT / 'selection.json'))['winner']
    out, ids, lines = dict(rule="per N in {5,6}: mean over seeds 123/124/125 of FID-10k (seeds 9000000-9009999) of _ema, A' vs the A/B winner; strictly lower wins, tie -> existing", prior=prior), [], []
    for n in NS_S:
        sc = {c: [fid.get(f'ours_{name_of(c, n, s)}_ema_val10k') for s in SEEDS] for c in (prior, 'As')}
        assert all(v is not None for c in sc for v in sc[c]), sc
        m = {c: float(np.mean(v)) for c, v in sc.items()}
        win = 'As' if m['As'] < m[prior] else prior
        out[f'N{n}'] = dict(mean_fid10k_ema=m, winner=win)
        if win == 'As':
            for s in SEEDS:
                for v in ('final', 'ema'):
                    ctl = f"{name_of('As', n, s)}_{v}"
                    sh = [sbatch(f'{ctl}_50k{i}', eval_walls(n)[1], shard_cmd(ctl, i, 2, 50000, 0, '_50k')) for i in range(2)]
                    ids += sh
                    lines.append(f'{ctl} 50k: {" ".join(sh)}')
    out['decided_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    json.dump(out, open(OUT / 'selection_freestart.json', 'w'), indent=1)
    print(json.dumps(out), flush=True)
    if ids:
        rep = sbatch('finAs_report', 66, f'{PY} {ME} report', 'afterany:' + ':'.join(ids), gpu=False)
        lines.append(f'report {rep}')
    with open(OUT / 'jobs.txt', 'a') as f:
        f.write('\n'.join(lines + [f"A' select: {json.dumps(out)}"]) + '\n')
    report()


def eval_walls(n):
    t = json.load(open(OC / 'edm2_img512' / 'logs' / 'ours_sanity.json'))
    per1k = n * t['guided_call_s_per_1k_imgs'] + t['decode_s_per_1k'] + 5
    return math.ceil(1.3 * VAL_N / 1000 * per1k / 60 + 6), math.ceil(1.3 * 25 * per1k / 60 + 6)


def submit():
    lines, ids = [], []
    g = sbatch('fin_gate', 10, f'{PY} {ME} gate')
    lines.append(f'gate {g}')
    evals = []
    for c, obj in CANDS.items():
        for n in NS:
            for s in SEEDS:
                nm = name_of(c, n, s)
                d = sbatch(nm, 42, f'{PY} {STRUCT} design --arm A4no2 --n {n} --seed {s} --objective {obj} --variants --name {nm} --ctl-dir {CTL}', f'afterok:{g}')
                e = sbatch(f'{nm}_ema_val10k', eval_walls(n)[0], shard_cmd(f'{nm}_ema', 0, 1, VAL_N, VAL_SEED, '_val10k'), f'afterok:{d}')
                evals.append(e)
                ids += [d, e]
                lines.append(f'{nm}: design {d} ema_val10k {e}')
    sel = sbatch('fin_select', 66, f'{PY} {ME} select', 'afterok:' + ':'.join(evals), gpu=False)
    lines.append(f'select (submits winner 50k + report) {sel}')
    (OUT / 'jobs.txt').write_text('\n'.join(lines) + '\nall: ' + ' '.join([g] + ids + [sel]) + '\n')
    print('\n'.join(lines))


def rows():
    return [json.loads(l) for l in open(RES) if l.strip()] if RES.exists() else []


def select():
    fid = {r['method']: r['fid'] for r in rows()}
    score = {c: [fid.get(f'ours_{name_of(c, n, s)}_ema_val10k') for n in NS for s in SEEDS] for c in CANDS}
    missing = {c: sum(v is None for v in score[c]) for c in CANDS}
    assert not any(missing.values()), missing
    mean = {c: float(np.mean(v)) for c, v in score.items()}
    win = min(mean, key=mean.get)
    sel = dict(rule='mean over seeds 123/124/125 and N3-6 of FID-10k (seeds 9000000-9009999) of the _ema iterate; lower wins', mean_fid10k_ema=mean, winner=win, decided_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    json.dump(sel, open(OUT / 'selection.json', 'w'), indent=1)
    print(json.dumps(sel), flush=True)
    ids, lines = [], [f'selected {win} ({mean})']
    for n in NS:
        for s in SEEDS:
            for v in ('final', 'ema'):
                ctl = f'{name_of(win, n, s)}_{v}'
                sh = [sbatch(f'{ctl}_50k{i}', eval_walls(n)[1], shard_cmd(ctl, i, 2, 50000, 0, '_50k')) for i in range(2)]
                ids += sh
                lines.append(f'{ctl} 50k: {" ".join(sh)}')
    rep = sbatch('fin_report', 66, f'{PY} {ME} report', 'afterany:' + ':'.join(ids), gpu=False)
    lines.append(f'report {rep}')
    with open(OUT / 'jobs.txt', 'a') as f:
        f.write('\n'.join(lines) + '\nselect-stage: ' + ' '.join(ids + [rep]) + '\n')
    report()


def report():
    R = {r['method']: r for r in rows()}
    sel = json.load(open(OUT / 'selection.json')) if (OUT / 'selection.json').exists() else {}
    lines = ['| cand | N | seed | a_0 final | a_0 ema | sigma_N final | sigma_N ema | FID-10k val (ema) | FD-DINOv2-10k val (ema) | FID-50k final | FD-DINOv2-50k final | FID-50k ema | FD-DINOv2-50k ema |', '|' + '---|' * 13]
    f = lambda r, k: f'{r[k]:.3f}' if r else '-'
    for c in list(CANDS) + ['As']:
        for n in (NS_S if c == 'As' else NS):
            for s in SEEDS:
                nm = name_of(c, n, s)
                aa = {v: json.load(open(CTL / f'{nm}_{v}.json'))['a'] if (CTL / f'{nm}_{v}.json').exists() else None for v in ('final', 'ema')}
                aN = {v: aa[v][-1] if aa[v] else None for v in aa}
                a0 = lambda v: f'{aa[v][0]:.3f}' if aa[v] else '-'
                v10, f50, e50 = (R.get(f'ours_{nm}_{x}') for x in ('ema_val10k', 'final_50k', 'ema_50k'))
                sN = lambda v: f'{aN[v]:.4f}' if aN[v] is not None else '-'
                lines.append(f"| {c} | {n} | {s} | {a0('final')} | {a0('ema')} | {sN('final')} | {sN('ema')} | {f(v10, 'fid')} | {f(v10, 'fd_dinov2')} | {f(f50, 'fid')} | {f(f50, 'fd_dinov2')} | {f(e50, 'fid')} | {f(e50, 'fd_dinov2')} |")
    sel_s = json.load(open(OUT / 'selection_freestart.json')) if (OUT / 'selection_freestart.json').exists() else {}
    txt = '\n'.join(lines) + f"\n\nSelection: {json.dumps(sel)}\nA' selection: {json.dumps(sel_s)}\n"
    rd = (OUT / 'README.md').read_text().split('<!-- results -->')[0]
    (OUT / 'README.md').write_text(rd + '<!-- results -->\n## Results (auto, final_edm2.py report)\n' + txt)
    print(txt, flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['gate', 'submit', 'select', 'report', 'gate_s', 'submit_s', 'select_s'])
    a = pa.parse_args()
    dict(gate=gate, submit=submit, select=select, report=report, gate_s=gate_s, submit_s=submit_s, select_s=select_s)[a.cmd]()


if __name__ == '__main__':
    main()
