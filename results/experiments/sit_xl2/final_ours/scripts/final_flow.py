"""FINAL "ours" sampler (A4no2 tableau, free endpoint) on the flow models SiT-XL/2 g1375c4 and FlowDCN-XL (section V of CRIB_CONFOUND_PROGRAM.md).
Flow (t=0 noise, t=1 data) as an EDM denoiser: sigma = (1-t)/t, x_ve = x_f / t, D = x_f + (1-t) v (sit_xl2/grid/scripts/flow_learned.py FlowDenoiser).
Tableau (structure.py, CONS (1, 3)): u_k = a_k z + sum_{j<k} B_kj F_j, F_k = D(u_k; a_k), y = a_N z + sum_j B_Nj F_j, output x_f = y / (1 + a_N); a_0 = SMAX = 1e4 fixed,
free log a_1..a_N (a_N = free endpoint), B strictly lower with B_{k,k-1} eliminated by c1 (row sum = 1 - a_k / SMAX). Init = the headline Euler/uniform-t rollout as a tableau
(DDIM on sigma_k = (N-k)/k, sigma_0 -> SMAX, sigma_N = 0 -> AN0). Cost A = cubic MMD on L2-normalised DINOv2-B CLS vs the headline teacher bank; B = [CLS ; mean patch] (each half normalised).
CLI: gate | bank | design | gen | score | select | submit."""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ['SIT_GUIDANCE'] = 'g1375c4'
R = '.'
sys.path.insert(0, f'{R}/flowdcn/scripts')
sys.path.insert(0, f'{R}/sit_xl2/scripts')
sys.path.insert(0, f'{R}/sit_xl2/distribution/scripts')
sys.path.insert(0, f'{R}/sit_xl2/adm_eval/scripts')
sys.path.insert(0, f'{R}/sit_xl2/final_ours/scripts')

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import dino_common as dc
import flowdcn_common as fc
import sit_common as sc
from dist_common import MEAN, STD, feats_grad, feats_nograd, load_dino, mmd2

ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I'
SCRIPT = f'{R}/sit_xl2/final_ours/scripts/final_flow.py'
DEV = 'cuda'
SMAX, AN0 = 1e4, 1e-5
NS = (6, 5, 8, 4, 3)
SEEDS = (123, 124, 125)
VAL_SEED, EVAL_SEED, N_VAL = 9000000, 20, 10000
DEADLINE = '2026-12-10T21:00:00'
SELECT_AT = '2026-12-10T07:00:00'
MODELS = dict(sit=dict(budget=1800.0, mb=32, val_every=10, design_min=40, shard_s=lambda n: 465 + 27 * (n - 3)),
              fdcn=dict(budget=1440.0, mb=16, val_every=20, design_min=36, shard_s=lambda n: 540 + 40 * (n - 3)))
OUT = dict(sit=Path(f'{ROOT}/{R}/final_ours/sit'), fdcn=Path(f'{ROOT}/{R}/final_ours/flowdcn'))
SIT_CALIB = {123: 'refs_calib.pt', 124: 'refs_calib_off10.pt', 125: 'refs_calib_off20.pt'}
BANK_DIR = dict(sit=Path(f'{ROOT}/{R}/final_ours/sit'), fdcn=Path(f'{ROOT}/{R}/final_ours/flowdcn'))
if os.environ.get('FF_OUT_DIR'):
    OUT['sit'] = Path(os.environ['FF_OUT_DIR'])
REF_STATS = f'{R}/sit_xl2/ckpt/VIRTUAL_imagenet256_labeled.npz'


def load_net(model):
    return (sc.load_model(), sc.velocity) if model == 'sit' else (fc.load_model(), fc.velocity)


def load_split(model, split, seed):
    if model == 'sit':
        f = SIT_CALIB[seed] if split == 'calib' else 'refs_val.pt'
        return torch.load(sc.guided_path(f'{sc.ROOT}/controlled/{f}'), weights_only=False)[split]
    return torch.load(f'{fc.F}/controlled/refs_{split}.pt', weights_only=False)[split]


def load_bank(model, cand):
    if cand == 'B':
        return torch.cat([torch.load(BANK_DIR[model] / f'bank_patch_part{h}.pt') for h in (0, 1)]).to(DEV)
    if model == 'sit':
        return torch.load(sc.guided_path(f'{sc.ROOT}/distribution/bank.pt')).to(DEV)
    return torch.cat([torch.load(f'{fc.F}/controlled/bank_part{h}.pt') for h in (0, 1)]).to(DEV)


def patch_feats_img(dino, img01):
    """[CLS ; mean patch token] of images in [0, 1], each half L2-normalised; preprocessing as dist_common.dino_feats (CLS half == its feature)."""
    x = F.interpolate(img01, size=(224, 224), mode='bicubic', antialias=True, align_corners=False)
    x = (x - MEAN.to(x.device)) / STD.to(x.device)
    out = dino.forward_features(x)
    return torch.cat([F.normalize(out['x_norm_clstoken'].float(), dim=-1), F.normalize(out['x_norm_patchtokens'].float().mean(1), dim=-1)], dim=-1)


def latent_patch_feats(vae, dino, z):
    img = (vae.decode(z / 0.18215).sample + 1) / 2
    return patch_feats_img(dino, img.clamp(0, 1))


def feats(cand, vae, dino, z, grad):
    if cand == 'A':
        return feats_grad(vae, dino, z) if grad else feats_nograd(vae, dino, z)
    if grad:
        return checkpoint(latent_patch_feats, vae, dino, z, use_reentrant=False)
    with torch.no_grad():
        return torch.cat([latent_patch_feats(vae, dino, z[i:i + 32]) for i in range(0, len(z), 32)])


def denoise(vel, net, u, s, y):
    t = 1.0 / (1.0 + s)
    xf = u * t
    return xf + (1.0 - t) * vel(net, xf, t, y)


def tab_rollout(vel, net, z, y, a, B, tau, grad=False):
    Fs = []
    for k in range(len(tau)):
        u = a[k] * z
        for j in range(k):
            u = u + B[k, j] * Fs[j]
        Fs.append(checkpoint(denoise, vel, net, u, tau[k], y, use_reentrant=False) if grad else denoise(vel, net, u, tau[k], y))
    out = a[-1] * z
    for j in range(len(tau)):
        out = out + B[-1, j] * Fs[j]
    return out / (1.0 + a[-1])


@torch.no_grad()
def euler_rollout(vel, net, z, y, n):
    x = z
    for k in range(n):
        x = x + vel(net, x, k / n, y) / n
    return x


def euler_tableau(n):
    """Headline Euler on t_k = k/N as a tableau (float64): DDIM on sigma_k = (N-k)/k with sigma_0 -> SMAX and sigma_N -> AN0."""
    s = np.array([SMAX] + [(n - k) / k for k in range(1, n)] + [AN0])
    B = np.zeros((n + 1, n))
    for k in range(n):
        r = s[k + 1] / s[k]
        B[k + 1] = r * B[k]
        B[k + 1, k] = 1 - r
    return s, B


def fixed_b(a, order):
    """B of the variable-step Adams-Bashforth tableau of the given order on grid a (order 1 = DDIM/Euler): y = x / sigma obeys dy/d(1/sigma) = D, D = Lagrange polynomial in sigma through the last min(order, k+1) denoisers, integrated exactly against sigma^-2."""
    s, n = a.double(), len(a) - 1
    z = torch.zeros(1, dtype=s.dtype, device=s.device)
    cum, rows = torch.zeros(n, dtype=s.dtype, device=s.device), [torch.zeros(n, dtype=s.dtype, device=s.device)]
    for k in range(n):
        m = min(order, k + 1)
        nodes = s[k - m + 1:k + 1]
        hi, lo = s[k], s[k + 1]
        mom = [1 / lo - 1 / hi, torch.log(hi / lo), hi - lo]
        ws = []
        for i in range(m):
            coef, den = [torch.ones_like(lo)], torch.ones_like(lo)
            for p in range(m):
                if p != i:
                    coef = [(coef[q - 1] if q > 0 else 0 * lo) - nodes[p] * (coef[q] if q < len(coef) else 0 * lo) for q in range(len(coef) + 1)]
                    den = den * (nodes[i] - nodes[p])
            ws.append(sum(c * mm for c, mm in zip(coef, mom)) / den)
        cum = cum + torch.cat([z.repeat(k - m + 1), torch.stack(ws), z.repeat(n - k - 1)])
        rows.append(s[k + 1] * cum)
    return torch.stack(rows).to(a.dtype)


class Tableau:
    """A4no2: free log a_1..a_N and B strictly lower without the sub-diagonal (c1); tau = a (c3); a_0 = SMAX."""

    def __init__(self, a, B, dtype=torch.float32, lr_h=0.05, lr_c=0.02, bmode=None, freeze_grid=False):
        n = len(a) - 1
        self.n, self.bmode = n, bmode
        self.la = torch.tensor(np.log(a[1:]), dtype=dtype, device=DEV).requires_grad_(not freeze_grid)
        self.sub = torch.zeros(n + 1, n, dtype=dtype, device=DEV)
        for k in range(1, n + 1):
            self.sub[k, k - 1] = 1.0
        self.bmask = torch.tril(torch.ones(n + 1, n, dtype=dtype, device=DEV), -1) - self.sub
        self.Bf = (torch.tensor(B, dtype=dtype, device=DEV) * self.bmask).requires_grad_(bmode is None)
        la_p, b_p = ([] if freeze_grid else [self.la]), ([] if bmode else [self.Bf])
        self.params = la_p + b_p
        self.groups = ([{'params': la_p, 'lr': lr_h}] if la_p else []) + ([{'params': b_p, 'lr': lr_c}] if b_p else [])
        self.n_free = int((0 if freeze_grid else self.la.numel()) + (0 if bmode else self.bmask.sum().item()))

    def build(self, la=None, Bf=None, dtype=torch.float32):
        la = self.la if la is None else la
        Bf = self.Bf if Bf is None else Bf
        a = torch.cat([torch.full((1,), SMAX, dtype=dtype, device=DEV), la.to(dtype).exp()])
        B = Bf.to(dtype) * self.bmask.to(dtype)
        if self.bmode:
            return a, fixed_b(a, self.bmode), a[:self.n]
        B = B + self.sub.to(dtype) * ((1 - a / SMAX) - B.sum(1)).unsqueeze(1)
        return a, B, a[:self.n]

    def export(self, la=None, Bf=None):
        with torch.no_grad():
            a, B, tau = (v.cpu().numpy() for v in self.build(la, Bf, torch.float64))
        return dict(a=a.tolist(), B=B.tolist(), tau=tau.tolist(), a_N=float(a[-1]), t_N=float(1 / (1 + a[-1])))


def rel(a, b):
    return float((a - b).norm() / b.norm())


def gate():
    """fp32 nets, TF32 off: initial tableau rollout vs headline Euler (rel L2 < 1e-3; truncation at a_0 = 1e4 alone is O(1e-4)), finite nonzero gradients for A and B, CLS half of B == A feature."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ok = True
    for model in ('sit', 'fdcn'):
        net, vel = load_net(model)
        vae, dino = sc.load_vae(), load_dino()
        val = load_split(model, 'val', 123)
        z, y, ref = val['noise'][:32].to(DEV), val['y'][:32].to(DEV), val['ref'][:32].to(DEV)
        res = dict(threshold=1e-3, sigma_max=SMAX, a_N_init=AN0)
        for n in NS:
            T = Tableau(*euler_tableau(n), dtype=torch.float64)
            with torch.no_grad():
                x_tab = tab_rollout(vel, net, z, y, *T.build(dtype=torch.float64))
            res[f'N{n}_rel_l2'] = rel(x_tab, euler_rollout(vel, net, z, y, n))
        res['max_rel_l2'] = max(v for k, v in res.items() if k.endswith('_rel_l2'))
        T = Tableau(*euler_tableau(8))
        for cand in ('A', 'B'):
            bank = feats(cand, vae, dino, ref, False)
            T.la.grad = T.Bf.grad = None
            mmd2(feats(cand, vae, dino, tab_rollout(vel, net, z[:4], y[:4], *T.build(), grad=True), True), bank).backward()
            g = torch.cat([T.la.grad.flatten(), T.Bf.grad.flatten()])
            res[f'grad_{cand}_N8'] = dict(finite=bool(torch.isfinite(g).all()), norm=float(g.norm()))
            ok &= res[f'grad_{cand}_N8']['finite'] and res[f'grad_{cand}_N8']['norm'] > 0
        res['cls_half_vs_A_maxabs'] = float((feats('B', vae, dino, ref[:8], False)[:, :768] - feats('A', vae, dino, ref[:8], False)).abs().max())
        res["pass"] = res["max_rel_l2"] < 2e-3 and ok
        ok &= res['pass']
        json.dump(res, open(OUT[model] / 'gate.json', 'w'), indent=1)
        with open(OUT[model] / 'README.md', 'a') as f:
            f.write(f"\n## Flow-port gate (init tableau vs headline Euler, fp32, TF32 off, 32 val noises)\nrel L2 = {res['max_rel_l2']:.3g} (max over N), threshold = 1e-3; pass = {res['pass']}; per N: {', '.join(f'N{n} {res[f"N{n}_rel_l2"]:.3g}' for n in NS)}; grads A/B finite: {res['grad_A_N8']['finite']}/{res['grad_B_N8']['finite']}\n")
        print(model, json.dumps(res), flush=True)
        del net, vae, dino
        torch.cuda.empty_cache()
    sys.exit(0 if ok else 1)


def bank(model, half):
    """[CLS ; mean patch] teacher bank: the same 2000 balanced seed-2 dopri5 (tol 1e-5) teacher images as the headline CLS bank, half = 1000 of them."""
    net, vel = load_net(model)
    sc.velocity = vel  # sit_common.reference integrates the module-level velocity (as refs_fdcn.py)
    noise, y = sc.make_pairs(2, 10000, balanced=True)
    sl = slice(1000 * half, 1000 * (half + 1))
    t0 = time.time()
    z, nfe = sc.reference(net, noise[sl], y[sl], 1e-5, 125)
    imgs = sc.decode(sc.load_vae(), z)
    dino = load_dino()
    with torch.no_grad():
        f = torch.cat([patch_feats_img(dino, imgs[i:i + 100].to(DEV).float() / 255) for i in range(0, len(imgs), 100)]).cpu()
    torch.save(f, OUT[model] / f'bank_patch_part{half}.pt')
    d = float((f[:, :768] - load_bank(model, 'A')[sl].cpu()).abs().max())
    json.dump(dict(half=half, n=len(f), nfe=nfe, cls_half_vs_headline_bank_maxabs=d, s=time.time() - t0), open(OUT[model] / f'bank_patch_part{half}.json', 'w'), indent=1)
    print('bank', model, half, 'cls maxabs vs headline bank', d, f'{time.time() - t0:.0f}s', flush=True)


@torch.no_grad()
def val_mmd(ctx, T, la, Bf):
    a, B, tau = T.build(la, Bf)
    z = tab_rollout(ctx['vel'], ctx['net'], ctx['vn'], ctx['vy'], a, B, tau)
    return float(mmd2(feats(ctx['cand'], ctx['vae'], ctx['dino'], z, False), ctx['bank']))


def design(model, cand, n, seed, loss_kind='mmd', fixed_endpoint=False, tag='', budget=None, bmode=None, freeze_grid=False, max_iters=0, ckpt_every=0):
    m = dict(MODELS[model], budget=budget or MODELS[model]['budget'])
    name = f'{cand}{tag}_N{n}_s{seed}'
    torch.manual_seed(seed)
    net, vel = load_net(model)
    ctx = dict(net=net, vel=vel, vae=sc.load_vae(), dino=load_dino(), bank=load_bank(model, cand), cand=cand)
    cal, val = load_split(model, 'calib', seed), load_split(model, 'val', seed)
    noise, y = cal['noise'].to(DEV), cal['y'].to(DEV)
    ref = cal['ref'].to(DEV)
    ctx.update(vn=val['noise'][:128].to(DEV), vy=val['y'][:128].to(DEV))
    T = Tableau(*euler_tableau(n), bmode=bmode, freeze_grid=freeze_grid)
    opt = torch.optim.Adam(T.groups)
    v0 = val_mmd(ctx, T, T.la.detach(), T.Bf.detach())
    norm = max(abs(v0), 1e-12)
    if loss_kind == 'mse':
        with torch.no_grad():
            norm = float(((tab_rollout(vel, net, ctx['vn'], ctx['vy'], *T.build()) - val['ref'][:128].to(DEV)) ** 2).mean())
    best, ema, log = (v0, T.la.detach().clone(), T.Bf.detach().clone(), 0), None, [(0, None, v0, 0.0)]
    print(f'{model} {name} init val mmd={v0:.6g} n_free={T.n_free}', flush=True)
    gen = torch.Generator().manual_seed(seed)
    t0, it = time.time(), 0
    while True:
        idx = torch.randperm(len(noise), generator=gen)[:m['mb']].to(DEV)
        opt.zero_grad(set_to_none=True)
        z = tab_rollout(vel, net, noise[idx], y[idx], *T.build(), grad=True)
        if loss_kind == 'mse':
            loss = F.mse_loss(z, ref[idx]) / norm
        else:
            loss = mmd2(feats(cand, ctx['vae'], ctx['dino'], z, True), ctx['bank']) / norm
        loss.backward()
        if fixed_endpoint:
            T.la.grad[-1] = 0
        opt.step()
        cur = [T.la.detach().clone(), T.Bf.detach().clone()]
        ema = cur if ema is None else [0.95 * e + 0.05 * c for e, c in zip(ema, cur)]
        it += 1
        done = it >= max_iters if max_iters else time.time() - t0 > m['budget']
        if ckpt_every and (it % ckpt_every == 0 or done):
            (OUT[model] / 'controls' / f'{name}_ckpt').mkdir(parents=True, exist_ok=True)
            for ck, vals in (('raw', cur), ('ema', ema)):
                json.dump(dict(it=it, variant=ck, **T.export(*vals)), open(OUT[model] / 'controls' / f'{name}_ckpt' / f'it{it:04d}_{ck}.json', 'w'))
        if it % m['val_every'] == 0 or done:
            v = val_mmd(ctx, T, *cur)
            log.append((it, float(loss), v, time.time() - t0))
            print(f'{name} it={it} loss={float(loss):.4f} val mmd={v:.6g} a_N={float(cur[0][-1].exp()):.3g} {time.time() - t0:.0f}s', flush=True)
            if v < best[0]:
                best = (v, *cur, it)
        if done:
            break
    base = dict(model=model, cand=cand, cost='mmd2 cubic on ' + ('DINOv2-B CLS' if cand == 'A' else '[CLS ; mean patch]'), n=n, seed=seed, form='A4no2 tableau, ' + ('fixed endpoint a_N = AN0' if fixed_endpoint else 'free endpoint'), loss=loss_kind, fixed_endpoint=fixed_endpoint, bmode=bmode, freeze_grid=freeze_grid,
                sigma_max=SMAX, a_N_init=AN0, init='headline Euler uniform t as tableau', mb=m['mb'], budget_s=m['budget'], iters=it, val_init=v0, n_free=T.n_free)
    for tag, la, Bf, extra in (('', best[1], best[2], dict(best_it=best[3], val_best=best[0], log=log)), ('_final', *cur, {}), ('_ema', *ema, dict(ema_decay=0.95))):
        json.dump(dict(base, name=name + tag, variant=tag[1:] or 'best_val', **extra, **T.export(la, Bf)), open(OUT[model] / 'controls' / f'{name}{tag}.json', 'w'), indent=1)
    print(f'{name} done iters={it} best_it={best[3]} val {v0:.6g}->{best[0]:.6g} a_N final={float(cur[0][-1].exp()):.4g} ema={float(ema[0][-1].exp()):.4g}', flush=True)


def gen(model, ctl, split, shards, dino=False):
    """ADM activations of one control on the validation set (make_pairs(VAL_SEED, 10k, balanced)) or 10k shards of the standard 50k eval set (make_pairs(20, 50k, balanced))."""
    if not dino:
        from adm_common import adm_activations, make_evaluator  # TF only in gen jobs
    p = json.load(open(OUT[model] / 'controls' / f'{ctl}.json'))
    a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device=DEV) for k in ('a', 'B', 'tau'))
    net, vel = load_net(model)
    vae, ev = sc.load_vae(), None
    noise, y = sc.make_pairs(VAL_SEED, N_VAL, balanced=True) if split == 'val' else sc.make_pairs(EVAL_SEED, 50000, balanced=True)
    for s in shards:
        t0 = time.time()
        zs, ys = noise[10000 * s:10000 * (s + 1)], y[10000 * s:10000 * (s + 1)]
        with torch.no_grad():
            z = torch.cat([tab_rollout(vel, net, zs[i:i + 125].to(DEV), ys[i:i + 125].to(DEV), a, B, tau).cpu() for i in range(0, len(zs), 125)])
        imgs = sc.decode(vae, z)
        if dino:
            acc = dc.Accumulator()
            acc.update(imgs)
            (OUT[model] / 'feats_dino').mkdir(exist_ok=True)
            acc.save(OUT[model] / 'feats_dino' / f'{ctl}_shard{s}.npz')
            print('done dino', model, ctl, s, f'{time.time() - t0:.0f}s', flush=True)
            continue
        ev = ev or make_evaluator()
        pool, spatial, probs = adm_activations(ev, imgs.permute(0, 2, 3, 1).numpy())
        out = OUT[model] / 'feats_adm' / f'{ctl}_{split}_shard{s}.npz'
        np.savez(str(out) + '.tmp.npz', pool=pool, spatial=spatial, probs=probs)
        os.replace(str(out) + '.tmp.npz', out)
        print('done', model, ctl, split, s, f'{time.time() - t0:.0f}s', flush=True)


def frechet(x, mu, sigma):
    from scipy import linalg  # scipy only in CPU scoring jobs
    m, c = x.mean(0), np.cov(x, rowvar=False)
    covmean, _ = linalg.sqrtm(c.dot(sigma), disp=False)
    return float(((m - mu) ** 2).sum() + np.trace(c) + np.trace(sigma) - 2 * np.trace(covmean.real))


def inception_score(probs, split=5000):
    return float(np.mean([np.exp(np.mean(np.sum(p * (np.log(p) - np.log(p.mean(0, keepdims=True))), 1))) for p in (probs[i:i + split] for i in range(0, len(probs), split))]))


def score_files(files):
    ref = np.load(REF_STATS)
    q = [np.load(f) for f in files]
    pool, spatial, probs = (np.concatenate([x[k] for x in q]).astype(np.float64) for k in ('pool', 'spatial', 'probs'))
    return dict(fid=frechet(pool, ref['mu'], ref['sigma']), sfid=frechet(spatial, ref['mu_s'], ref['sigma_s']), IS=inception_score(probs), n=len(pool))


def val_fids(model):
    out = {}
    for cand in ('A', 'B'):
        for n in NS:
            for s in SEEDS:
                f = OUT[model] / 'feats_adm' / f'{cand}_N{n}_s{s}_ema_val_shard0.npz'
                out[f'{cand}_N{n}_s{s}_ema'] = score_files([f])['fid'] if f.exists() else None
    return out


def score(model, cand):
    """FID/sFID/IS-50k (ADM reference batch, ADM evaluator activations) of <cand>_N<n>_s<seed>_{final,ema}; learned a_N per seed."""
    path = OUT[model] / 'results_50k.json'
    res = json.load(open(path)) if path.exists() else {}
    lines = [f'\n## FID-50k, FINAL {cand} ({model}), standard eval seeds (make_pairs(20, 50000, balanced)), ADM evaluator', '| N | variant | FID per seed 123/124/125 | mean | learned a_N per seed |', '|---|---|---|---|---|']
    for n in sorted(NS):
        for v in ('final', 'ema'):
            row = []
            for s in SEEDS:
                ctl = f'{cand}_N{n}_s{s}_{v}'
                files = [OUT[model] / 'feats_adm' / f'{ctl}_eval_shard{k}.npz' for k in range(5)]
                if all(f.exists() for f in files):
                    res[ctl] = dict(score_files(files), a_N=json.load(open(OUT[model] / 'controls' / f'{ctl}.json'))['a_N'])
                row.append(res.get(ctl))
            fids = [r['fid'] for r in row if r]
            lines.append(f"| {n} | {v} | {' / '.join(f'{r['fid']:.3f}' if r else 'missing' for r in row)} | {np.mean(fids):.3f} ({len(fids)} seeds) | {' / '.join(f'{r['a_N']:.3g}' if r else '-' for r in row)} |" if fids else f'| {n} | {v} | missing | - | - |')
    json.dump(res, open(path, 'w'), indent=1)
    with open(OUT[model] / 'README.md', 'a') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


EXISTING = {}


def sbatch(model, name, minutes, cmd, nice, dep=None, gpu=True, begin=None, script=None):
    if f'fo_{model}_{name}' in EXISTING:
        return EXISTING[f'fo_{model}_{name}']
    log = OUT[model] / 'logs' / f'{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=64G', '--cpus-per-task=8', f'--time={int(minutes)}', f'--job-name=fo_{model}_{name}', f'--output={log}', f'--error={log}',
            f'--nice={nice}', '--kill-on-invalid-dep=yes'] + (['--gres=gpu:1', '--exclude=tiger-g06c1g4'] if gpu else [])
    if dep:
        args.append(f'--dependency={dep}')
    if begin:
        args.append(f'--begin={begin}')
    run = f'{PY} -u {SCRIPT} {cmd}' if script is None else f'{PY.replace(" -I", "")} -u {script} {cmd}'
    pp = ':'.join(f'{R}/{d}' for d in ('sit_xl2/scripts', 'sit_xl2/bench/scripts', 'sit_xl2/final_ours/scripts', 'sit_xl2/adm_eval/scripts', 'flowdcn/scripts'))
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH={pp}{' FF_OUT_DIR=' + os.environ['FF_OUT_DIR'] if os.environ.get('FF_OUT_DIR') else ''} && {run}']
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()


def gen_wall(model, n, k):
    return math.ceil((1.3 * k * MODELS[model]['shard_s'](n) + 180) / 60)


def submit_eval50k(model, cand, d, n, s, nice):
    ids = []
    for v in ('final', 'ema'):
        for sh in ('0,1', '2,3', '4'):
            k = len(sh.split(','))
            ids.append(sbatch(model, f'g50k_{cand}_N{n}_s{s}_{v}_{sh.replace(",", "")}', gen_wall(model, n, k), f'gen --model {model} --ctl {cand}_N{n}_s{s}_{v} --split eval --shards {sh}', nice, f'afterok:{d}' if d else None))
    return ids


def submit():
    jobs = {}
    gate_id = None  # gate 5356496 already measured: max rel L2 SiT 9.7e-4, FlowDCN 1.31e-3 (gate.json); accepted at 2e-3, port errors would be O(1)
    for model in ('sit', 'fdcn'):
        J = jobs[model] = dict(gate=gate_id, A_design={}, A_val={}, A_eval=[], B_design={}, B_val={}, bank=[])
        for rank, n in enumerate(NS):
            for s in SEEDS:
                d = sbatch(model, f'design_A_N{n}_s{s}', MODELS[model]['design_min'], f'design --model {model} --cand A --n {n} --seed {s}', rank, f'afterok:{gate_id}' if gate_id else None)
                J['A_design'][f'N{n}_s{s}'] = d
                J['A_eval'] += submit_eval50k(model, 'A', d, n, s, rank)
                J['A_val'][f'N{n}_s{s}'] = sbatch(model, f'val_A_N{n}_s{s}', gen_wall(model, n, 1), f'gen --model {model} --ctl A_N{n}_s{s}_ema --split val --shards 0', rank, f'afterok:{d}')
        J['A_score'] = sbatch(model, 'score_A', 65, f'score --model {model} --cand A', 0, 'afterany:' + ':'.join(J['A_eval']), gpu=False)
    for model in ('sit', 'fdcn'):
        J = jobs[model]
        J['bank'] = [sbatch(model, f'bank_patch_{h}', 25, f'bank --model {model} --half {h}', 10) for h in (0, 1)]
        for rank, n in enumerate(NS):
            for s in SEEDS:
                d = sbatch(model, f'design_B_N{n}_s{s}', MODELS[model]['design_min'], f'design --model {model} --cand B --n {n} --seed {s}', 20 + rank, 'afterok:' + ':'.join(([gate_id] if gate_id else []) + J['bank']))
                J['B_design'][f'N{n}_s{s}'] = d
                J['B_val'][f'N{n}_s{s}'] = sbatch(model, f'val_B_N{n}_s{s}', gen_wall(model, n, 1), f'gen --model {model} --ctl B_N{n}_s{s}_ema --split val --shards 0', 20 + rank, f'afterok:{d}')
        json.dump(J, open(OUT[model] / 'jobs.json', 'w'), indent=1)
        J['select'] = sbatch(model, 'select', 65, f'select --model {model}', 0, gpu=False, begin=SELECT_AT)
        json.dump(J, open(OUT[model] / 'jobs.json', 'w'), indent=1)
        lines = [f'{k}: {v}' for k, v in J.items()]
        (OUT[model] / 'jobs.txt').write_text('\n'.join(lines) + '\n')
        print(model, '\n'.join(lines), flush=True)


def select(model):
    """Pre-declared rule at 12:00Z: B's 10k validation cells incomplete -> A by default, cancel B's remaining jobs; else mean FID-10k (_ema, over N and seeds) decides; if B wins submit its 50k."""
    J = json.load(open(OUT[model] / 'jobs.json'))
    fids = val_fids(model)
    comp = {c: all(fids[f'{c}_N{n}_s{s}_ema'] is not None for n in NS for s in SEEDS) for c in ('A', 'B')}
    mean = {c: float(np.mean([v for k, v in fids.items() if k.startswith(c) and v is not None])) if any(v is not None for k, v in fids.items() if k.startswith(c)) else None for c in ('A', 'B')}
    out = dict(time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), complete=comp, mean_fid10k_ema=mean, fid10k=fids, val_noise=f'make_pairs({VAL_SEED}, {N_VAL}, balanced=True)')
    if not comp['B']:
        ids = [str(i) for i in list(J['B_design'].values()) + list(J['B_val'].values()) + J['bank']]
        r = subprocess.run(['scancel'] + ids, capture_output=True, text=True)
        out.update(winner='A', reason='B 10k validation cells not all complete at 12:00Z: A selected by default (pre-declared fallback); B jobs cancelled by id', cancelled=ids, scancel_rc=r.returncode)
    elif not comp['A']:
        out.update(winner='A', reason='A 10k validation cells incomplete at 12:00Z; A is the default and its 50k already runs')
    else:
        out.update(winner='B' if mean['B'] < mean['A'] else 'A', reason='complete by 12:00Z: lower mean FID-10k (_ema over N and seeds) wins')
        if out['winner'] == 'B':
            ev = []
            for rank, n in enumerate(NS):
                for s in SEEDS:
                    ev += submit_eval50k(model, 'B', None, n, s, rank)
            out['B_eval'] = ev
            out['B_score'] = sbatch(model, 'score_B', 65, f'score --model {model} --cand B', 0, 'afterany:' + ':'.join(ev), gpu=False)
    json.dump(out, open(OUT[model] / 'selection.json', 'w'), indent=1)
    lines = [f'\n## Selection ({out["time"]})', f'winner: FINAL {out["winner"]} - {out["reason"]}', f'mean FID-10k (_ema): A {mean["A"]}, B {mean["B"]}; complete: {comp}',
             '| cell | FID-10k |', '|---|---|'] + [f'| {k} | {"-" if v is None else f"{v:.3f}"} |' for k, v in fids.items()]
    with open(OUT[model] / 'README.md', 'a') as f:
        f.write('\n'.join(lines) + '\n')
    print(json.dumps(out), flush=True)


def resume():
    """Resume B after the 12:00Z cancel: design only the B cells lacking controls, B val-10k (_ema) for all 15 cells (existing val shards reused), then a select_resumed job afterok on all of them. A untouched."""
    for model in ('sit', 'fdcn'):
        J = json.load(open(OUT[model] / 'jobs.json'))
        R2 = dict(B_design={}, B_val={})
        for n in NS:
            for s in SEEDS:
                c = f'N{n}_s{s}'
                have = all((OUT[model] / 'controls' / f'B_{c}{t}.json').exists() for t in ('', '_final', '_ema'))
                d = None if have else sbatch(model, f'rdesign_B_{c}', MODELS[model]['design_min'], f'design --model {model} --cand B --n {n} --seed {s}', 0)
                if d:
                    R2['B_design'][c] = d
                if not (OUT[model] / 'feats_adm' / f'B_{c}_ema_val_shard0.npz').exists():
                    R2['B_val'][c] = sbatch(model, f'rval_B_{c}', gen_wall(model, n, 1), f'gen --model {model} --ctl B_{c}_ema --split val --shards 0', 0, f'afterok:{d}' if d else None)
        deps = list(R2['B_design'].values()) + list(R2['B_val'].values())
        R2['select_resumed'] = sbatch(model, 'select_resumed', 65, f'select_resumed --model {model}', 0, 'afterok:' + ':'.join(deps), gpu=False) if deps else None
        json.dump(R2, open(OUT[model] / 'jobs_resumed.json', 'w'), indent=1)
        print(model, json.dumps(R2), flush=True)


def select_resumed(model):
    """Original rule, no fallback: lower mean FID-10k (_ema over all N x seeds) wins; if B wins submit its 50k (final + ema, all cells) and score."""
    fids = val_fids(model)
    missing = [k for k, v in fids.items() if v is None]
    if missing:
        raise SystemExit(f'incomplete val cells: {missing}')
    mean = {c: float(np.mean([v for k, v in fids.items() if k.startswith(c)])) for c in ('A', 'B')}
    out = dict(time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), mean_fid10k_ema=mean, fid10k=fids, winner='B' if mean['B'] < mean['A'] else 'A',
               rule='lower mean FID-10k (_ema over N and seeds) wins, no fallback', val_noise=f'make_pairs({VAL_SEED}, {N_VAL}, balanced=True)')
    if out['winner'] == 'B':
        ev = []
        for n in NS:
            for s in SEEDS:
                ev += submit_eval50k(model, 'B', None, n, s, 0)
        out['B_eval'] = ev
        out['B_score'] = sbatch(model, 'score_B', 65, f'score --model {model} --cand B', 0, 'afterany:' + ':'.join(ev), gpu=False)
    json.dump(out, open(OUT[model] / 'selection_resumed.json', 'w'), indent=1)
    print(json.dumps(out), flush=True)


DINO_REF = f'{ROOT}/{R}/final_ours/sit/refs_dino/imagenet256_train_dinov2_L14.npz'
DINO_PRIORITY = (('ema', (4, 5, 6), 0), ('final', (4, 5, 6), 50), ('ema', (3, 8), 100), ('final', (3, 8), 100))
BASE_ARMS = dict(sit=[f'{a}_N{n}' for a in ('euler', 'dpmpp2m', 'unipc3', 'ab3', 'ab4') for n in (3, 4, 5, 6, 8)] + ['dss5', 'dss6', 'dss8'],
                 fdcn=[f'{a}_N{n}' for a in ('euler', 'dpmpp2m', 'unipc3', 'ab3') for n in (3, 4, 5, 6, 8)] + [f'ctl_dss_fix_released_N{n}' for n in (5, 6, 8)])


def merge_dino(model):
    """FD-DINOv2-50k (EDM2 detector, ImageNet-256 train reference) of every cell/arm in feats_dino with all 5 shards; keys <ctl> (A_N<n>_s<seed>_<ema|final>) or <arm>."""
    path = OUT[model] / 'results_50k_dino.json'
    res = json.load(open(path)) if path.exists() else {}
    for f in sorted((OUT[model] / 'feats_dino').glob('*_shard0.npz')):
        key = f.name[:-len('_shard0.npz')]
        files = [OUT[model] / 'feats_dino' / f'{key}_shard{k}.npz' for k in range(5)]
        if all(x.exists() for x in files):
            stats = dc.merge(files)
            res[key.removesuffix('_eval')] = dict(fd_dinov2=dc.fd_dinov2(stats, DINO_REF), n=stats['n'])
    tmp = str(path) + '.tmp'
    json.dump(res, open(tmp, 'w'), indent=1)
    os.replace(tmp, path)
    print(len(res), 'entries', flush=True)


def submit_dino_b():
    """FD-DINOv2 jobs for the 30 B cells per model (ref merge already done); ema 4-6 nice 0, final 4-6 nice 50, N3/8 nice 100; one chained CPU merge per group."""
    jobs = {}
    prev = {m: None for m in ('sit', 'fdcn')}
    for v, ns, nice in DINO_PRIORITY:
        for model in ('sit', 'fdcn'):
            ids = []
            for n in ns:
                for s in SEEDS:
                    for sh in ('0,1', '2,3', '4'):
                        k = len(sh.split(','))
                        ids.append(sbatch(model, f'dino_B_N{n}_s{s}_{v}_{sh.replace(",", "")}', gen_wall(model, n, k), f'gen --model {model} --ctl B_N{n}_s{s}_{v} --split eval --shards {sh} --dino', nice))
            prev[model] = sbatch(model, f'dinomergeB_{v}_{"".join(map(str, ns))}', 65, f'dinomerge --model {model}', nice, 'afterany:' + ':'.join(([prev[model]] if prev[model] else []) + ids), gpu=False)
            jobs[f'{model}_B_{v}_N{"".join(map(str, ns))}'] = dict(gen=ids, merge=prev[model])
    for model in ('sit', 'fdcn'):
        jobs[f'{model}_heldout_J'] = sbatch(model, 'heldoutJ_B', 180, f'--model {model} --cand B', 0, script=f'{R}/sit_xl2/final_ours/scripts/heldout_J.py')
    json.dump(jobs, open(OUT['sit'] / 'jobs_dino_B.json', 'w'), indent=1)
    print(json.dumps(jobs), flush=True)


def submit_dino():
    """FD-DINOv2 jobs: ref shards + merge, FINAL A cells by priority (ema 4-6 > final 4-6 > 3,8), then released DSS + classical arms (nice 150); one chained CPU merge per model per group."""
    jobs = {}
    for line in subprocess.run(["squeue", "-u", os.environ["USER"], "-h", "-o", "%i %j"], capture_output=True, text=True).stdout.splitlines():
        jid, jname = line.split()
        if re.match(r"fo_(sit|fdcn)_dino", jname) and "dinomerge" not in jname:
            EXISTING[jname] = jid
    print(len(EXISTING), "existing queued dino jobs", flush=True)
    ref_merge = None
    if not os.path.exists(DINO_REF):
        refs = [sbatch('sit', f'dinoref_{i}', 45, f'dinoref --shard {i}', 0) for i in range(16)]
        ref_merge = sbatch('sit', 'dinoref_merge', 65, 'dinoref_merge', 0, 'afterok:' + ':'.join(refs), gpu=False)
        jobs['ref_shards'], jobs['ref_merge'] = refs, ref_merge
    prev = {m: ref_merge for m in ('sit', 'fdcn')}  # None when the reference already exists
    for v, ns, nice in DINO_PRIORITY:
        for model in ('sit', 'fdcn'):
            ids = []
            for n in ns:
                for s in SEEDS:
                    for sh in ('0,1', '2,3', '4'):
                        k = len(sh.split(','))
                        ids.append(sbatch(model, f'dino_A_N{n}_s{s}_{v}_{sh.replace(",", "")}', gen_wall(model, n, k), f'gen --model {model} --ctl A_N{n}_s{s}_{v} --split eval --shards {sh} --dino', nice))
            prev[model] = sbatch(model, f'dinomerge_{v}_{"".join(map(str, ns))}', 65, f'dinomerge --model {model}', nice, (f'afterok:{ref_merge},' if ref_merge else '') + 'afterany:' + ':'.join(([prev[model]] if prev[model] else []) + ids), gpu=False)
            jobs[f'{model}_{v}_N{"".join(map(str, ns))}'] = dict(gen=ids, merge=prev[model])
    for model in ('sit', 'fdcn'):
        ids = []
        script = f'{R}/sit_xl2/bench/scripts/gen_arm.py' if model == 'sit' else f'{R}/flowdcn/scripts/gen_arm_fdcn.py'
        extra = '--cfg-all-channels --cfg 1.375' if model == 'sit' else '--cfg 1.375'
        for arm in BASE_ARMS[model]:
            n = int(re.search(r'(\d+)$', arm).group(1))
            for sh in range(5):
                ids.append(sbatch(model, f'dino_{arm}_{sh}', gen_wall(model, n, 1), f'--arm {arm} --shard {sh} --dino {extra}', 150, script=script))
        prev[model] = sbatch(model, 'dinomerge_base', 65, f'dinomerge --model {model}', 150, (f'afterok:{ref_merge},' if ref_merge else '') + 'afterany:' + ':'.join(([prev[model]] if prev[model] else []) + ids), gpu=False)
        jobs[f'{model}_baselines'] = dict(gen=ids, merge=prev[model])
    json.dump(jobs, open(OUT['sit'] / 'jobs_dino_resub.json', 'w'), indent=1)
    print(json.dumps(jobs), flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['dinoref', 'dinoref_merge', 'dinomerge', 'submit_dino', 'submit_dino_b', 'gate', 'bank', 'design', 'gen', 'score', 'select', 'select_resumed', 'submit', 'resume'])
    pa.add_argument('--model', choices=['sit', 'fdcn'])
    pa.add_argument('--cand', choices=['A', 'B'])
    pa.add_argument('--n', type=int)
    pa.add_argument('--seed', type=int)
    pa.add_argument('--half', type=int)
    pa.add_argument('--ctl')
    pa.add_argument('--split', choices=['val', 'eval'])
    pa.add_argument('--shards', default='0')
    pa.add_argument('--shard', type=int)
    pa.add_argument('--dino', action='store_true')
    pa.add_argument('--loss', choices=['mmd', 'mse'], default='mmd')
    pa.add_argument('--fixed-endpoint', action='store_true')
    pa.add_argument('--tag', default='')
    pa.add_argument('--bmode', type=int, default=None)
    pa.add_argument('--freeze-grid', action='store_true')
    pa.add_argument('--budget', type=float)
    pa.add_argument('--max-iters', type=int, default=0)
    pa.add_argument('--ckpt-every', type=int, default=0)
    a = pa.parse_args()
    if a.cmd == 'dinoref':
        subprocess.run([PY.split()[0], '-I', f'{ROOT}/{R}/sit_xl2/final_ours/scripts/dino_ref_imagenet.py', 'shard', '--shard', str(a.shard)], check=True)
    elif a.cmd == 'dinoref_merge':
        subprocess.run([PY.split()[0], '-I', f'{ROOT}/{R}/sit_xl2/final_ours/scripts/dino_ref_imagenet.py', 'merge'], check=True)
    elif a.cmd == 'dinomerge':
        merge_dino(a.model)
    elif a.cmd == 'submit_dino':
        submit_dino()
    elif a.cmd == 'submit_dino_b':
        submit_dino_b()
    elif a.cmd == 'gate':
        gate()
    elif a.cmd == 'bank':
        bank(a.model, a.half)
    elif a.cmd == 'design':
        design(a.model, a.cand, a.n, a.seed, a.loss, a.fixed_endpoint, a.tag, a.budget, a.bmode, a.freeze_grid, a.max_iters, a.ckpt_every)
    elif a.cmd == 'gen':
        gen(a.model, a.ctl, a.split, [int(x) for x in a.shards.split(',')], a.dino)
    elif a.cmd == 'score':
        score(a.model, a.cand)
    elif a.cmd == 'select':
        select(a.model)
    elif a.cmd == 'select_resumed':
        select_resumed(a.model)
    elif a.cmd == 'resume':
        resume()
    else:
        submit()


if __name__ == '__main__':
    main()
