"""Optimizer test on FINAL A flow cells (SiT N4, FlowDCN N6; seeds 123-125): Arm 1 SGD Robbins-Monro (lr0 from the init gradient norm), Arm 2 full-batch L-BFGS (strong Wolfe) on 512 fixed train noises.
Imports final_flow and changes ONLY the optimizer. CLI: check | design | heldout | collect | submit."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import final_flow as ff  # noqa: E402
import heldout_J as hj  # noqa: E402

BASE = Path(ff.ROOT) / ff.R / 'sit_xl2/final_ours/optim'
ORIG = dict(ff.OUT)
CELL = dict(sit=dict(n=4, k0=80), fdcn=dict(n=6, k0=55))
ARMS = ('sgd', 'lbfgs')
VARIANTS = dict(sgd=('final', 'ema'), lbfgs=('final',), **{k: ('final', 'ema') for k in ('adam64', 'adam64_long', 'adam64_mb32')})
ADAM = dict(adam64=(128, 1800), adam64_long=(128, 7200), adam64_mb32=(32, 1800))
ARMS_ALL = ARMS + tuple(ADAM)
N_TRAIN = 512
for m in CELL:
    ff.OUT[m] = BASE / m
SCRIPT = BASE / 'scripts/optim_test.py'


def make_ctx(model, seed):
    net, vel = ff.load_net(model)
    ctx = dict(net=net, vel=vel, vae=ff.sc.load_vae(), dino=ff.load_dino(), bank=ff.load_bank(model, 'A'), cand='A')
    cal, val = ff.load_split(model, 'calib', seed), ff.load_split(model, 'val', seed)
    ctx.update(vn=val['noise'][:128].to(ff.DEV), vy=val['y'][:128].to(ff.DEV))
    return ctx, cal['noise'].to(ff.DEV), cal['y'].to(ff.DEV)


def mb_loss(ctx, T, noise, y, norm):
    z = ff.tab_rollout(ctx['vel'], ctx['net'], noise, y, *T.build(), grad=True)
    return ff.mmd2(ff.feats('A', ctx['vae'], ctx['dino'], z, True), ctx['bank']) / norm


def full_batch(ctx, T, noise, y, chunk, norm, need_grad=True):
    """Exact full-batch J (float64 MMD) and gradient: features without grad, dJ/dfeat in float64, then chunked vjp through rollout+decode+DINO."""
    bank = ctx['bank'].double()
    with torch.no_grad():
        fs = torch.cat([ff.feats('A', ctx['vae'], ctx['dino'], ff.tab_rollout(ctx['vel'], ctx['net'], noise[i:i + chunk], y[i:i + chunk], *T.build()), False) for i in range(0, len(noise), chunk)]).double()
    fs.requires_grad_(True)
    J = ff.mmd2(fs, bank) / norm
    if not need_grad:
        return float(J), None
    G, = torch.autograd.grad(J, fs)
    gl, gb = torch.zeros_like(T.la, dtype=torch.float64), torch.zeros_like(T.Bf, dtype=torch.float64)
    for i in range(0, len(noise), chunk):
        T.la.grad = T.Bf.grad = None
        z = ff.tab_rollout(ctx['vel'], ctx['net'], noise[i:i + chunk], y[i:i + chunk], *T.build(), grad=True)
        f = ff.feats('A', ctx['vae'], ctx['dino'], z, True)
        f.backward(G[i:i + chunk].to(f.dtype))
        gl += T.la.grad.double()
        gb += T.Bf.grad.double()
    T.la.grad, T.Bf.grad = gl.float(), gb.float()
    return float(J), (gl, gb)


def check(model, arm, seed=123):
    n, mb = CELL[model]['n'], ff.MODELS[model]['mb']
    torch.manual_seed(seed)
    ctx, noise, y = make_ctx(model, seed)
    T = ff.Tableau(*ff.euler_tableau(n))
    ref = json.load(open(ORIG[model] / 'controls' / f'A_N{n}_s{seed}_final.json'))['val_init']
    v0 = ff.val_mmd(ctx, T, T.la.detach(), T.Bf.detach())
    res = dict(model=model, arm=arm, n=n, val_init=v0, finalA_val_init=ref, init_rel_diff=abs(v0 - ref) / ref)
    ok = res['init_rel_diff'] < 1e-3
    idx = torch.randperm(len(noise), generator=torch.Generator().manual_seed(seed))
    sel = idx[:mb] if arm == 'sgd' else idx[:64]
    nz, yy = noise[sel], y[sel]
    norm = max(abs(v0), 1e-12)
    if arm == 'sgd':
        T.la.grad = T.Bf.grad = None
        mb_loss(ctx, T, nz, yy, norm).backward()
        fn = lambda: float(mb_loss(ctx, T, nz, yy, norm))
    else:
        full_batch(ctx, T, nz, yy, mb, norm)
        fn = lambda: full_batch(ctx, T, nz, yy, mb, norm, False)[0]
    g = [T.la.grad.clone(), (T.Bf.grad * T.bmask).clone()]
    res['grad_norm'] = float(torch.cat([x.flatten() for x in g]).norm())
    gen = torch.Generator(device='cpu').manual_seed(7)
    p0 = [T.la.detach().clone(), T.Bf.detach().clone()]
    res['dirs'] = []
    for _ in range(3):
        d = [torch.randn(p.shape, generator=gen).to(ff.DEV) * m for p, m in zip(p0, (torch.ones_like(p0[0]), T.bmask))]
        nrm = torch.sqrt(sum((x ** 2).sum() for x in d))
        d = [x / nrm for x in d]
        h = 1e-2
        vals = []
        for sgn in (1, -1):
            with torch.no_grad():
                T.la.copy_(p0[0] + sgn * h * d[0])
                T.Bf.copy_(p0[1] + sgn * h * d[1])
            vals.append(fn())
        with torch.no_grad():
            T.la.copy_(p0[0])
            T.Bf.copy_(p0[1])
        fd = (vals[0] - vals[1]) / (2 * h)
        ad = float(sum((a * b).sum() for a, b in zip(g, d)))
        res['dirs'].append(dict(fd=fd, autograd=ad, rel=abs(fd - ad) / max(abs(ad), 1e-12)))
    ok &= all(r['rel'] < 0.1 for r in res['dirs'])
    res['pass'] = bool(ok)
    json.dump(res, open(BASE / model / 'check' / f'{arm}.json', 'w'), indent=1)
    print(json.dumps(res), flush=True)
    sys.exit(0 if ok else 1)


def jpair(ctx, T, nz, yy, chunk, norm):
    with torch.no_grad():
        fs = torch.cat([ff.feats('A', ctx['vae'], ctx['dino'], ff.tab_rollout(ctx['vel'], ctx['net'], nz[i:i + chunk], yy[i:i + chunk], *T.build()), False) for i in range(0, len(nz), chunk)])
        return float(ff.mmd2(fs, ctx['bank']) / norm), float(ff.mmd2(fs.double(), ctx['bank'].double()) / norm)


def repeat(model, arm, seed=123):
    mb, n = ff.MODELS[model]['mb'], CELL[model]['n']
    torch.manual_seed(seed)
    ctx, noise, y = make_ctx(model, seed)
    T = ff.Tableau(*ff.euler_tableau(n))
    v0 = ff.val_mmd(ctx, T, T.la.detach(), T.Bf.detach())
    norm = max(abs(v0), 1e-12)
    idx = torch.randperm(len(noise), generator=torch.Generator().manual_seed(seed))
    sel = idx[:mb] if arm == 'sgd' else idx[:64]
    nz, yy = noise[sel], y[sel]
    res = dict(model=model, arm=arm, n_noises=len(sel), norm=norm, J_repeats=[jpair(ctx, T, nz, yy, mb, norm) for _ in range(3)], note='each repeat is [J_float32_mmd, J_float64_mmd]')
    gs = []
    for _ in range(2):
        T.la.grad = T.Bf.grad = None
        if arm == 'sgd':
            mb_loss(ctx, T, nz, yy, norm).backward()
        else:
            full_batch(ctx, T, nz, yy, mb, norm)
        gs.append([T.la.grad.clone(), (T.Bf.grad * T.bmask).clone()])
    gen = torch.Generator(device='cpu').manual_seed(7)
    p0 = [T.la.detach().clone(), T.Bf.detach().clone()]
    res['dirs'] = []
    for _ in range(3):
        d = [torch.randn(p.shape, generator=gen).to(ff.DEV) * m for p, m in zip(p0, (torch.ones_like(p0[0]), T.bmask))]
        nrm = torch.sqrt(sum((x ** 2).sum() for x in d))
        d = [x / nrm for x in d]
        r = dict(autograd=[float(sum((a * b).sum() for a, b in zip(g, d))) for g in gs], fd={})
        for h in (1e-2, 1e-3, 1e-4):
            vals = []
            for sgn in (1, -1):
                with torch.no_grad():
                    T.la.copy_(p0[0] + sgn * h * d[0])
                    T.Bf.copy_(p0[1] + sgn * h * d[1])
                vals.append(jpair(ctx, T, nz, yy, mb, norm))
            r['fd'][str(h)] = dict(f32=(vals[0][0] - vals[1][0]) / (2 * h), f64=(vals[0][1] - vals[1][1]) / (2 * h), J_plus=vals[0], J_minus=vals[1])
        with torch.no_grad():
            T.la.copy_(p0[0])
            T.Bf.copy_(p0[1])
        res['dirs'].append(r)
    json.dump(res, open(BASE / model / 'check' / f'repeat_{arm}.json', 'w'), indent=1)
    print(json.dumps(res), flush=True)


def save_controls(model, name, base, T, variants):
    for tag, (la, Bf), extra in variants:
        json.dump(dict(base, name=name + tag, variant=tag[1:], **extra, **T.export(la, Bf)), open(ff.OUT[model] / 'controls' / f'{name}{tag}.json', 'w'), indent=1)


def design(model, arm, seed):
    m, n = ff.MODELS[model], CELL[model]['n']
    name = f'{arm}_N{n}_s{seed}'
    torch.manual_seed(seed)
    ctx, noise, y = make_ctx(model, seed)
    T = ff.Tableau(*ff.euler_tableau(n))
    v0 = ff.val_mmd(ctx, T, T.la.detach(), T.Bf.detach())
    norm = max(abs(v0), 1e-12)
    log = [(0, None, v0, 0.0)]
    base = dict(model=model, cand='A', cost='mmd2 cubic on DINOv2-B CLS', n=n, seed=seed, form='A4no2 tableau, free endpoint', sigma_max=ff.SMAX, a_N_init=ff.AN0,
                init='headline Euler uniform t as tableau', budget_s=m['budget'], val_init=v0, n_free=T.n_free, arm=arm)
    print(f'{model} {name} init val mmd={v0:.6g} n_free={T.n_free}', flush=True)
    gen = torch.Generator().manual_seed(seed)
    t0, it = time.time(), 0
    if arm in ADAM:
        mb64, budget = ADAM[arm]
        opt = torch.optim.Adam(T.groups)
        lr_base = [g['lr'] for g in opt.param_groups]
        ema = None
        while True:
            el = time.time() - t0
            for g, l0 in zip(opt.param_groups, lr_base):
                g['lr'] = l0 * 0.5 * (1 + math.cos(math.pi * min(el / budget, 1.0)))
            idx = torch.randperm(len(noise), generator=gen)[:mb64].to(ff.DEV)
            opt.zero_grad(set_to_none=True)
            loss, _ = full_batch(ctx, T, noise[idx], y[idx], 32, norm)
            opt.step()
            cur = [T.la.detach().clone(), T.Bf.detach().clone()]
            ema = cur if ema is None else [0.95 * e + 0.05 * c for e, c in zip(ema, cur)]
            it += 1
            done = time.time() - t0 > budget
            if it % m['val_every'] == 0 or done:
                v = ff.val_mmd(ctx, T, *cur)
                log.append((it, float(loss), v, time.time() - t0))
                print(f'{name} it={it} loss={float(loss):.4f} val mmd={v:.6g} a_N={float(cur[0][-1].exp()):.3g} lr={opt.param_groups[0]["lr"]:.4g} {time.time() - t0:.0f}s', flush=True)
            if done:
                break
        base.update(budget_s=budget, mb=mb64, iters=it, loss_dtype='float64', lr_log_a=0.05, lr_coeffs=0.02, schedule='cosine to 0 over wall, per-second', log=log)
        save_controls(model, name, base, T, [('_final', cur, {}), ('_ema', ema, dict(ema_decay=0.95))])
    elif arm == 'sgd':
        k0, dim_c = CELL[model]['k0'], int(T.bmask.sum().item())
        lr0, ema = None, None
        while True:
            idx = torch.randperm(len(noise), generator=gen)[:m['mb']].to(ff.DEV)
            T.la.grad = T.Bf.grad = None
            loss = mb_loss(ctx, T, noise[idx], y[idx], norm)
            loss.backward()
            if lr0 is None:
                lr0 = (0.05 * math.sqrt(T.la.numel()) / float(T.la.grad.norm()), 0.02 * math.sqrt(dim_c) / float(T.Bf.grad.norm()))
                json.dump(dict(lr0_log_a=lr0[0], lr0_coeffs=lr0[1], k0=k0, g0_norm_log_a=float(T.la.grad.norm()), g0_norm_coeffs=float(T.Bf.grad.norm()), dim_log_a=T.la.numel(), dim_coeffs=dim_c), open(ff.OUT[model] / f'lr0_{name}.json', 'w'), indent=1)
                print(f'{name} lr0 log_a={lr0[0]:.6g} coeffs={lr0[1]:.6g} k0={k0}', flush=True)
            s = 1.0 / (1.0 + it / k0)
            with torch.no_grad():
                T.la -= lr0[0] * s * T.la.grad
                T.Bf -= lr0[1] * s * T.Bf.grad
            cur = [T.la.detach().clone(), T.Bf.detach().clone()]
            ema = cur if ema is None else [0.95 * e + 0.05 * c for e, c in zip(ema, cur)]
            it += 1
            done = time.time() - t0 > m['budget']
            if it % m['val_every'] == 0 or done:
                v = ff.val_mmd(ctx, T, *cur)
                log.append((it, float(loss), v, time.time() - t0))
                print(f'{name} it={it} loss={float(loss):.4f} val mmd={v:.6g} a_N={float(cur[0][-1].exp()):.3g} lr_scale={s:.3f} {time.time() - t0:.0f}s', flush=True)
            if done:
                break
        base.update(mb=m['mb'], iters=it, lr0_log_a=lr0[0], lr0_coeffs=lr0[1], k0=k0, schedule='lr_k = lr0/(1+k/k0), no momentum', log=log)
        save_controls(model, name, base, T, [('_final', cur, {}), ('_ema', ema, dict(ema_decay=0.95))])
    else:
        sel = torch.randperm(len(noise), generator=torch.Generator().manual_seed(seed))[:N_TRAIN].to(ff.DEV)
        nz, yy = noise[sel], y[sel]
        chunk = m['mb']
        opt = torch.optim.LBFGS([T.la, T.Bf], lr=1.0, max_iter=5, max_eval=10, history_size=10, line_search_fn='strong_wolfe', tolerance_grad=1e-14, tolerance_change=1e-16)
        state = dict(norm=None, evals=0)

        def closure():
            opt.zero_grad()
            J, _ = full_batch(ctx, T, nz, yy, chunk, state['norm'] or 1.0)
            state['evals'] += 1
            if state['norm'] is None:
                state['norm'] = abs(J)
                print(f'{name} train J0={J:.6g} (norm)', flush=True)
                state['J'] = 1.0
                for p in (T.la, T.Bf):
                    p.grad = p.grad / state['norm']
                return torch.tensor(1.0, device=ff.DEV, dtype=torch.float64)
            state['J'] = J
            return torch.tensor(J, device=ff.DEV, dtype=torch.float64)

        while time.time() - t0 <= m['budget']:
            opt.step(closure)
            it += 1
            v = ff.val_mmd(ctx, T, T.la.detach(), T.Bf.detach())
            log.append((it, state['J'], v, time.time() - t0))
            print(f'{name} step={it} evals={state["evals"]} trainJ/J0={state["J"]:.5f} val mmd={v:.6g} a_N={float(T.la[-1].exp()):.3g} {time.time() - t0:.0f}s', flush=True)
        base.update(n_train=N_TRAIN, steps=it, evals=state['evals'], train_J0=state['norm'], history=10, line_search='strong_wolfe', log=log)
        save_controls(model, name, base, T, [('_final', (T.la.detach().clone(), T.Bf.detach().clone()), {})])
    print(f'{name} done iters={it} val {v0:.6g}->{log[-1][2]:.6g}', flush=True)


def heldout(model, arms=ARMS, tag=''):
    n = CELL[model]['n']
    ctx, _, _ = make_ctx(model, 123)
    test = hj.load_test(model)
    noise, y = test['noise'].to(ff.DEV), test['y'].to(ff.DEV)
    bank = ctx['bank'].double()
    out = {}
    cells = [(arm, v, ff.OUT[model]) for arm in arms for v in VARIANTS[arm]] + [('A', v, ORIG[model]) for v in ('final', 'ema')]
    for arm, v, d in cells:
        for s in ff.SEEDS:
            ctl = f'{arm}_N{n}_s{s}_{v}'
            p = json.load(open(d / 'controls' / f'{ctl}.json'))
            a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device=ff.DEV) for k in ('a', 'B', 'tau'))
            with torch.no_grad():
                z = torch.cat([ff.tab_rollout(ctx['vel'], ctx['net'], noise[i:i + 125], y[i:i + 125], a, B, tau) for i in range(0, len(noise), 125)])
                J = float(ff.mmd2(ff.feats('A', ctx['vae'], ctx['dino'], z, False).double(), bank))
            out[ctl if arm != 'A' else f'FINAL_{ctl}'] = dict(heldout_J_f64=J, arm=arm, variant=v, seed=s, n=n, n_test=len(noise))
            print(ctl, J, flush=True)
    json.dump(out, open(ff.OUT[model] / f'heldout_J{tag}.json', 'w'), indent=1)


def collect():
    res = {}
    for model in CELL:
        n, d = CELL[model]['n'], ff.OUT[model]
        r = res[model] = dict(cell=f'N{n}', heldout_J=json.load(open(d / 'heldout_J.json')) if (d / 'heldout_J.json').exists() else None, **{f'heldout_J_{k}': json.load(open(d / f'heldout_J_{k}.json')) for k in ADAM if (d / f'heldout_J_{k}.json').exists()}, fid50k={}, lr0={}, check={})
        for arm in ARMS_ALL:
            if (d / 'check' / f'{arm}.json').exists():
                r['check'][arm] = json.load(open(d / 'check' / f'{arm}.json'))
            for v in VARIANTS[arm]:
                for s in ff.SEEDS:
                    ctl = f'{arm}_N{n}_s{s}_{v}'
                    files = [d / 'feats_adm' / f'{ctl}_eval_shard{k}.npz' for k in range(5)]
                    if all(f.exists() for f in files):
                        r['fid50k'][ctl] = ff.score_files(files)
            for s in ff.SEEDS:
                p = d / f'lr0_{arm}_N{n}_s{s}.json'
                if arm == 'sgd' and p.exists():
                    r['lr0'][f'sgd_N{n}_s{s}'] = json.load(open(p))
    json.dump(res, open(BASE / 'results.json', 'w'), indent=1)
    print(json.dumps(res)[:3000], flush=True)


def sbatch(model, name, minutes, cmd, dep=None, gpu=True, env=''):
    log = BASE / 'logs' / f'fo_{model}_{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=64G', '--cpus-per-task=8', f'--time={int(minutes)}', f'--job-name=opt_{model}_{name}', f'--output={log}', f'--error={log}',
            '--nice=0', '--kill-on-invalid-dep=yes'] + (['--gres=gpu:1', '--exclude=tiger-g06c1g4'] if gpu else [])
    if dep:
        args.append(f'--dependency={dep}')
    pp = ':'.join(f'{ff.R}/{d}' for d in ('sit_xl2/scripts', 'sit_xl2/bench/scripts', 'sit_xl2/final_ours/scripts', 'sit_xl2/adm_eval/scripts', 'flowdcn/scripts'))
    args += ['--wrap', f'cd {ff.ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 {env}PYTHONPATH={pp} && {ff.PY} -u {SCRIPT} {cmd}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def submit(models, no_check):
    jobs = {}
    for sub in ('logs', 'check'):
        (BASE / sub).mkdir(exist_ok=True)
    for model in models:
        n = CELL[model]['n']
        for sub in ('controls', 'feats_adm'):
            (BASE / model / sub).mkdir(parents=True, exist_ok=True)
        (BASE / model / 'check').mkdir(exist_ok=True)
        J = jobs[model] = {}
        for arm in ARMS:
            chk = None if no_check else sbatch(model, f'check_{arm}', 10, f'check --model {model} --arm {arm}')
            J[f'check_{arm}'] = chk
            for s in ff.SEEDS:
                d = sbatch(model, f'design_{arm}_s{s}', ff.MODELS[model]['design_min'], f'design --model {model} --arm {arm} --seed {s}', f'afterok:{chk}' if chk else None)
                J[f'design_{arm}_s{s}'] = d
                for v in VARIANTS[arm]:
                    for sh in ('0,1', '2,3', '4'):
                        k = len(sh.split(','))
                        J[f'g50k_{arm}_s{s}_{v}_{sh.replace(",", "")}'] = sbatch(model, f'g50k_{arm}_s{s}_{v}_{sh.replace(",", "")}', ff.gen_wall(model, n, k), f'gen --model {model} --arm {arm} --seed {s} --variant {v} --shards {sh}', f'afterok:{d}')
        J['heldout'] = sbatch(model, 'heldout', 30, f'heldout --model {model}', 'afterok:' + ':'.join(v for k, v in J.items() if k.startswith('design')))
    allj = [v for J in jobs.values() for v in J.values() if v]
    jobs['collect'] = sbatch('both', 'collect', 65, 'collect', 'afterany:' + ':'.join(allj), gpu=False)
    json.dump(jobs, open(BASE / ('jobs_nocheck.json' if no_check else 'jobs.json'), 'w'), indent=1)
    print(json.dumps(jobs, indent=1), flush=True)


def submit_adam64(arms=('adam64',), out='jobs_adam64.json'):
    model, n, J = 'sit', CELL['sit']['n'], {}
    for sub in ('controls', 'feats_adm'):
        (BASE / model / sub).mkdir(parents=True, exist_ok=True)
    for arm in arms:
        wall_min = ff.MODELS[model]['design_min'] if ADAM[arm][1] <= 1800 else 140
        for s in ff.SEEDS:
            d = J[f'{arm}_design_s{s}'] = sbatch(model, f'design_{arm}_s{s}', wall_min, f'design --model {model} --arm {arm} --seed {s}')
            for v in VARIANTS[arm]:
                for sh in ('0,1', '2,3', '4'):
                    k = len(sh.split(','))
                    J[f'{arm}_g50k_s{s}_{v}_{sh.replace(",", "")}'] = sbatch(model, f'g50k_{arm}_s{s}_{v}_{sh.replace(",", "")}', ff.gen_wall(model, n, k), f'gen --model {model} --arm {arm} --seed {s} --variant {v} --shards {sh}', f'afterok:{d}')
        J[f'{arm}_heldout'] = sbatch(model, f'heldout_{arm}', 30, f'heldout --model {model} --arm {arm}', 'afterok:' + ':'.join(v for k, v in J.items() if k.startswith(arm + '_design')))
    J['collect'] = sbatch('both', 'collect_followup', 65, 'collect', 'afterany:' + ':'.join(J.values()), gpu=False)
    json.dump(J, open(BASE / out, 'w'), indent=1)
    print(json.dumps(J, indent=1), flush=True)


def backward_repeat(model, arm_unused=None, seed=123):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    mb, n = ff.MODELS[model]['mb'], CELL[model]['n']
    torch.manual_seed(seed)
    ctx, noise, y = make_ctx(model, seed)
    T = ff.Tableau(*ff.euler_tableau(n))
    norm = max(abs(ff.val_mmd(ctx, T, T.la.detach(), T.Bf.detach())), 1e-12)
    idx = torch.randperm(len(noise), generator=torch.Generator().manual_seed(seed))
    gen = torch.Generator(device='cpu').manual_seed(7)
    p0 = [T.la.detach().clone(), T.Bf.detach().clone()]
    dirs = []
    for _ in range(3):
        d = [torch.randn(p.shape, generator=gen).to(ff.DEV) * m for p, m in zip(p0, (torch.ones_like(p0[0]), T.bmask))]
        nrm = torch.sqrt(sum((x ** 2).sum() for x in d))
        dirs.append([x / nrm for x in d])

    def grad_once(bsz):
        nz, yy = noise[idx[:bsz]], y[idx[:bsz]]
        T.la.grad = T.Bf.grad = None
        if bsz == mb:
            mb_loss(ctx, T, nz, yy, norm).backward()
        else:
            full_batch(ctx, T, nz, yy, mb, norm)
        return torch.cat([T.la.grad.flatten(), (T.Bf.grad * T.bmask).flatten()]).double()

    nla = T.la.numel()
    dvecs = [torch.cat([d[0].flatten(), d[1].flatten()]).double() for d in dirs]
    res = {}
    for bsz in (mb, 64):
        for mode in ('plain', 'deterministic', 'warmup'):
            torch.use_deterministic_algorithms(mode == 'deterministic', warn_only=True)
            if mode == 'warmup':
                grad_once(bsz)
            gs = [grad_once(bsz) for _ in range(10)]
            dd = [[float(g @ dv) for dv in dvecs] for g in gs]
            rel = max(float((gi - gj).norm() / gi.norm()) for i, gi in enumerate(gs) for gj in gs[i + 1:])
            ddspread = [max(abs(a[k] - b[k]) for a in dd for b in dd) / max(abs(x[k]) for x in dd) for k in range(3)]
            res[f'batch{bsz}_{mode}'] = dict(directional_derivs=dd, grad_norms=[float(g.norm()) for g in gs], max_pairwise_rel_grad_diff=rel, dd_spread_rel=ddspread)
            print(f'batch{bsz}_{mode} max_pairwise_rel={rel:.4g} dd_spread_rel={ddspread}', flush=True)
    torch.use_deterministic_algorithms(False)
    json.dump(res, open(BASE / model / 'check' / 'backward_repeat.json', 'w'), indent=1)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['check', 'design', 'gen', 'heldout', 'collect', 'submit', 'repeat', 'submit_adam64', 'backward_repeat'])
    pa.add_argument('--model', choices=['sit', 'fdcn'])
    pa.add_argument('--arm', choices=list(ARMS_ALL))
    pa.add_argument('--seed', type=int)
    pa.add_argument('--variant')
    pa.add_argument('--shards', default='0')
    pa.add_argument('--no-check', action='store_true')
    pa.add_argument('--models', default='sit,fdcn')
    a = pa.parse_args()
    if a.cmd == 'check':
        check(a.model, a.arm)
    elif a.cmd == 'design':
        design(a.model, a.arm, a.seed)
    elif a.cmd == 'gen':
        ff.gen(a.model, f'{a.arm}_N{CELL[a.model]["n"]}_s{a.seed}_{a.variant}', 'eval', [int(x) for x in a.shards.split(',')])
    elif a.cmd == 'heldout':
        heldout(a.model, ARMS, '') if a.arm is None else heldout(a.model, (a.arm,), f'_{a.arm}')
    elif a.cmd == 'collect':
        collect()
    elif a.cmd == 'submit_adam64':
        submit_adam64(('adam64_long', 'adam64_mb32'), 'jobs_adam64_followup.json')
    elif a.cmd == 'backward_repeat':
        backward_repeat(a.model)
    elif a.cmd == 'repeat':
        repeat(a.model, a.arm)
    else:
        submit(a.models.split(','), a.no_check)


if __name__ == '__main__':
    main()
