"""E1b per-sample gradients along training: rerun FINAL B design (same seed, streams, recipe) capped at the original iteration count, raw + EMA tableaux saved every 25 iterations;
then for each checkpoint the E1 per-sample contributions g_i (256 held-out test noises, fp64 MMD, exactly e1.py) -> g [n_ckpt, 256, n_params], ratio ||sum g|| / sum ||g||, median pairwise cosine.
CLI: grads --model edm2|sit | match --model edm2|sit | submit [--sit]."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

R = '.'
ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
OC = Path(ROOT) / R
E1B = OC / 'final_ours' / 'analysis' / 'E1b'
sys.path.insert(0, str(OC / 'final_ours' / 'analysis' / 'E1' / 'scripts'))
import e1  # noqa: E402

PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I'
ME = f'{R}/final_ours/analysis/E1b/scripts/e1b.py'
CFG = dict(edm2=dict(n=4, seed=123, iters=402, name='finB_N4_s123', orig=OC / 'final_ours' / 'edm2' / 'controls'),
           sit=dict(n=4, seed=123, iters=799, name='B_N4_s123', orig=OC / 'final_ours' / 'sit' / 'controls'))
EVERY = 25


def ctl_dir(model):
    return E1B / model / 'controls'


def tableau(H, model, path):
    p = json.load(open(path))
    if model == 'edm2':
        return H.st.Tableau(*(np.array(p[k]) for k in ('a', 'B', 'tau')), H.st.CONS['A4no2'], torch.float32)
    return H.ff.Tableau(np.array(p['a']), np.array(p['B']))


def per_sample(H, T):
    """e1.run inner block: g_i = (dx_N^i/dU)^T grad_{x_N^i} K, rows (log a_1..a_N, free B entries), fp64 MMD."""
    mask = T.bmask.bool()
    with torch.no_grad():
        xN = torch.cat([H.roll(T, i, min(i + 32, e1.NT)) for i in range(0, e1.NT, 32)])
        f = torch.cat([H.feats(xN[i:i + 32], False) for i in range(0, e1.NT, 32)])
    f = f.double().requires_grad_(True)
    K = H.mmd(f)
    gf = torch.autograd.grad(K, f)[0]
    sc = 1.0 / max(float(gf.pow(2).mean().sqrt()), 1e-300)
    G = torch.zeros_like(xN)
    for i in range(0, e1.NT, e1.BS):
        zc = xN[i:i + e1.BS].detach().requires_grad_(True)
        H.feats(zc, True).backward((gf[i:i + e1.BS] * sc).float())
        G[i:i + e1.BS] = zc.grad
    rows = []
    for i in range(e1.NT):
        x = H.roll(T, i, i + 1)
        ga, gB = torch.autograd.grad(x, [T.la, T.Bf], grad_outputs=G[i:i + 1])
        rows.append(torch.cat([ga.double(), gB[mask].double()]) / sc)
    return torch.stack(rows), float(K)


def grads(model):
    c = CFG[model]
    H = e1.Edm2() if model == 'edm2' else e1.Sit()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = ctl_dir(model) / f"{c['name']}_ckpt"
    its = sorted({int(p.stem[2:6]) for p in ck.glob('it*_raw.json')})
    out, summ = {}, dict(model=model, n=c['n'], seed=c['seed'], iters=its, test_noises=e1.NT, definition='e1.py: g_i = (dx_N^i/dU)^T grad_{x_N^i} K, K = recipe-B mmd_patch, fp64 MMD; columns log a_1..a_N then free B entries')
    for tag in ('raw', 'ema'):
        gs, rows = [], []
        for it in its:
            g, K = per_sample(H, tableau(H, model, ck / f'it{it:04d}_{tag}.json'))
            s = e1.stats(g)
            rows.append(dict(it=it, K=K, ratio=s['ratio'], median_pairwise_cos=s['median_pairwise_cos'], norm_sum=s['norm_sum'], sum_norms=s['sum_norms']))
            gs.append(g.cpu().numpy())
            print(model, tag, it, 'K', K, 'ratio', s['ratio'], 'cos', s['median_pairwise_cos'], flush=True)
        out[tag] = np.stack(gs)
        summ[tag] = rows
    np.savez(E1B / f'{model}_N{c["n"]}_s{c["seed"]}_g.npz', raw=out['raw'], ema=out['ema'], iters=np.array(its))
    json.dump(summ, open(E1B / f'{model}_N{c["n"]}_s{c["seed"]}_summary.json', 'w'), indent=1)
    L = [f'## {model} N{c["n"]} s{c["seed"]}: per-checkpoint ratio ||sum g|| / sum ||g|| and median pairwise cosine (256 test noises, all params)', '', '| iter | K raw | ratio raw | cos raw | K ema | ratio ema | cos ema |', '|---|---|---|---|---|---|---|']
    for r, e in zip(summ['raw'], summ['ema']):
        L.append(f"| {r['it']} | {r['K']:.3e} | {r['ratio']:.4f} | {r['median_pairwise_cos']:.4f} | {e['K']:.3e} | {e['ratio']:.4f} | {e['median_pairwise_cos']:.4f} |")
    (E1B / f'{model}_table.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)


def match(model):
    c = CFG[model]
    L = []
    for v in ('final', 'ema'):
        new, old = (json.load(open(d / f"{c['name']}_{v}.json")) for d in (ctl_dir(model), c['orig']))
        da = float(np.abs(np.array(new['a']) - np.array(old['a'])).max())
        dB = float(np.abs(np.array(new['B']) - np.array(old['B'])).max())
        L.append(dict(variant=v, iters_new=new.get('iters'), iters_orig=old.get('iters'), max_abs_da=da, max_abs_dB=dB, max_rel_da=float((np.abs(np.array(new['a']) - np.array(old['a'])) / np.abs(np.array(old['a']))).max())))
    json.dump(L, open(E1B / f'{model}_match.json', 'w'), indent=1)
    print(json.dumps(L), flush=True)


def sbatch(name, minutes, cmd, dep=None, env=''):
    log = E1B / 'logs' / f'{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=64G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={minutes}', '--nice=0', '--gres=gpu:1',
            f'--job-name={name}', f'--output={log}', f'--error={log}'] + ([f'--dependency={dep}'] if dep else [])
    pp = ':'.join(f'{R}/{d}' for d in ('sit_xl2/scripts', 'sit_xl2/bench/scripts', 'sit_xl2/final_ours/scripts', 'sit_xl2/adm_eval/scripts', 'flowdcn/scripts'))
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH={pp} {env} && {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def submit(sit):
    (E1B / 'logs').mkdir(parents=True, exist_ok=True)
    jobs = {}
    for model in (('edm2', 'sit') if sit else ('edm2',)):
        c = CFG[model]
        ctl_dir(model).mkdir(parents=True, exist_ok=True)
        (E1B / model / 'logs').mkdir(parents=True, exist_ok=True)
        if model == 'edm2':
            d = sbatch('e1b_edm2_design', 70, f"{PY} {R}/edm2_img512/structure/scripts/structure.py design --arm A4no2 --n {c['n']} --seed {c['seed']} --objective mmd_patch --variants --name {c['name']} --ctl-dir {ctl_dir(model)} --max-iters {c['iters']} --ckpt-every {EVERY}")
        else:
            d = sbatch('e1b_sit_design', 75, f"{PY.replace(' -I', '')} -u {R}/sit_xl2/final_ours/scripts/final_flow.py design --model sit --cand B --n {c['n']} --seed {c['seed']} --max-iters {c['iters']} --ckpt-every {EVERY}", env=f'FF_OUT_DIR={E1B / model}')
        g = sbatch(f'e1b_{model}_grads', 240, f'{PY.replace(" -I", "")} -u {ME} grads --model {model}', f'afterok:{d}')
        m = sbatch(f'e1b_{model}_match', 10, f'{PY.replace(" -I", "")} -u {ME} match --model {model}', f'afterok:{d}')
        jobs[model] = dict(design=d, grads=g, match=m)
    json.dump(jobs, open(E1B / 'jobs.json', 'w'), indent=1)
    print(json.dumps(jobs), flush=True)


if __name__ == '__main__':
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['grads', 'match', 'submit'])
    pa.add_argument('--model', choices=['edm2', 'sit'])
    pa.add_argument('--sit', action='store_true')
    a = pa.parse_args()
    if a.cmd == 'grads':
        grads(a.model)
    elif a.cmd == 'match':
        match(a.model)
    else:
        submit(a.sit)
