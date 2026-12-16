"""a_N sweep for FINAL B (EDM2-S, N4, seed 125, mmd_patch, 1500 s, EMA) + endpoint-only edits + shadow price + Heun truncation.
CLI: submit | precheck | heldout | shadow | trunc | trunc_merge | collect."""
import argparse
import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
OUT = Path(__file__).resolve().parents[1]
EDM = OUT.parent
OC = EDM.parents[1]
sys.path.insert(0, str(OC / 'edm2_img512' / 'structure' / 'scripts'))
import structure as st  # noqa: E402

oc, de, ec = st.oc, st.de, st.ec
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I'
STRUCT = 'edm2_img512/structure/scripts/structure.py'
ME = 'final_ours/edm2/sigmaN/scripts/sigmaN.py'
CTL = OUT / 'controls'
RES = OUT / 'results.jsonl'
REF_CTL = EDM / 'controls'
REF = 'finB_N4_s125'
AN = (0.002, 0.005, 0.01, 0.02, 0.06, 0.1)
TRUNC_SIGMAS = (0.002, 0.01, 0.034, 0.1)
VAL_SEED, VAL_N = 9000000, 10000
N, SEED = 4, 125
NSHARD_TR, TR_N = 4, 10000


def tag(v):
    return str(v).replace('.', 'p')


def sbatch(name, minutes, cmd, dep=None, gpu=True):
    log = OUT / 'logs' / f'{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}', '--nice=0',
            f'--job-name={name}', f'--output={log}', f'--error={log}', '--kill-on-invalid-dep=yes'] + (['--gres=gpu:1'] if gpu else [])
    if dep:
        args.append(f'--dependency={dep}')
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && {cmd}']
    env = {k: v for k, v in os.environ.items() if not k.startswith('SLURM_') or k == 'SLURM_CONF'}
    return subprocess.run(args, check=True, capture_output=True, text=True, env=env).stdout.strip()


def val_wall():
    t = json.load(open(OC / 'edm2_img512' / 'logs' / 'ours_sanity.json'))
    return math.ceil(1.3 * VAL_N / 1000 * (N * t['guided_call_s_per_1k_imgs'] + t['decode_s_per_1k'] + 5) / 60 + 6)


def endpoint_controls():
    ref = json.load(open(REF_CTL / f'{REF}_ema.json'))
    names = []
    for v in AN:
        for kind in ('i', 'ii'):
            c = copy.deepcopy(ref)
            nm = f'sigN_ep{kind}_a{tag(v)}'
            s0 = sum(ref['B'][-1])
            c['a'][-1] = v
            if kind == 'ii':
                c['B'][-1] = [b * (1 - v / 80) / s0 for b in ref['B'][-1]]
            c.update(name=nm, method=f'ours_{nm}', endpoint_variant=kind, a_n_fixed=v)
            json.dump(c, open(CTL / f'{nm}.json', 'w'), indent=1)
            names.append(nm)
    return names


def submit():
    lines, allj = [], []
    pre = sbatch('sigN_precheck', 10, f'{PY} {ME} precheck')
    lines.append(f'precheck {pre}')
    allj.append(pre)
    vw = val_wall()
    des = {}
    for v in AN:
        nm = f'sigN_a{tag(v)}_s{SEED}'
        d = sbatch(nm, 42, f'{PY} {STRUCT} design --arm A4no2 --n {N} --seed {SEED} --objective mmd_patch --variants --a-n {v} --name {nm} --ctl-dir {CTL}')
        e = sbatch(f'{nm}_ema_val10k', vw, st_shard(f'{nm}_ema'), f'afterok:{d}')
        j = sbatch(f'{nm}_heldout', 20, f'{PY} {ME} heldout --names {nm}_ema,{nm}_final --out {OUT / "heldout" / (nm + ".json")}', f'afterok:{d}')
        des[v] = d
        allj += [d, e, j]
        lines.append(f'a_N={v}: design {d} ema_val10k {e} heldout_J {j}')
    sh = sbatch('sigN_shadow', 30, f'{PY} {ME} shadow --name sigN_a{tag(0.002)}_s{SEED}_ema', f'afterok:{des[0.002]}')
    allj.append(sh)
    lines.append(f'shadow price (afterok design a_N=0.002) {sh}')
    names = endpoint_controls()
    ev = []
    for nm in names:
        e = sbatch(f'{nm}_val10k', vw, st_shard(nm))
        ev.append(e)
    jj = sbatch('sigN_ep_heldout', 25, f'{PY} {ME} heldout --names {",".join(names)},{REF_CTL / (REF + "_ema")},{REF_CTL / (REF + "_final")} --out {OUT / "heldout" / "endpoints_ref.json"}')
    allj += ev + [jj]
    lines.append(f'endpoint val10k x{len(names)}: {" ".join(ev)} ; endpoint+reference heldout_J {jj}')
    tr = [sbatch(f'sigN_trunc{i}', 50, f'{PY} {ME} trunc --shard {i}') for i in range(NSHARD_TR)]
    tm = sbatch('sigN_trunc_merge', 20, f'{PY} {ME} trunc_merge', 'afterok:' + ':'.join(tr))
    allj += tr + [tm]
    lines.append(f'truncation shards {" ".join(tr)} merge {tm}')
    col = sbatch('sigN_collect', 10, f'{PY} {ME} collect', 'afterany:' + ':'.join(allj), gpu=False)
    lines.append(f'collect -> sigmaN/results.json {col}')
    (OUT / 'jobs.txt').write_text('\n'.join(lines) + '\nall: ' + ' '.join(allj + [col]) + '\n')
    print('\n'.join(lines))


def st_shard(ctl):
    return f'{PY} {STRUCT} shard --name {ctl} --shard 0 --nshards 1 --num-images {VAL_N} --seed-start {VAL_SEED} --suffix _val10k --ctl-dir {CTL} --results {RES}'


def ctl_path(name):
    p = Path(name)
    return p.with_name(p.name + '.json') if p.is_absolute() else CTL / f'{name}.json'


class Fixed:
    def __init__(self, a, B, tau):
        self.a, self.B, self.tau = a, B, tau

    def rollout(self, ctx, noise, labels):
        return st.tab_rollout(ctx['net'], ctx['gnet'], ctx['w'], noise, labels, self.a, self.B, self.tau)


def banks(ctx):
    return {'mmd': torch.load(oc.REFS / 'bank.pt')['feats'].to(st.DEV), 'mmd_patch': de.patch_bank(ctx, str(oc.REFS))}


def feats_of(ctx, roll, noise, labels, patch, batch=64):
    with torch.no_grad():
        return torch.cat([ctx['feat'](roll(noise[i:i + batch], labels[i:i + batch], False), patch=patch) for i in range(0, len(noise), batch)])


def j_val(ctx, roll, noise, labels, bank, patch):
    return float(oc.mmd2(feats_of(ctx, roll, noise, labels, patch).double(), bank.double()))


def j_grad(ctx, roll, plist, noise, labels, bank, patch, chunk=16):
    """J (fp64 MMD) and dJ/dparams: dJ/dfeatures from the no-grad feature pass, then chunked recompute-backward through rollout + decode + DINO."""
    f = feats_of(ctx, roll, noise, labels, patch).double().requires_grad_(True)
    j = oc.mmd2(f, bank.double())
    g, = torch.autograd.grad(j, f)
    grads = [torch.zeros_like(p) for p in plist]
    for i in range(0, len(noise), chunk):
        fc = ctx['feat'](roll(noise[i:i + chunk], labels[i:i + chunk], True), grad=True, chunk=2, patch=patch)
        gs = torch.autograd.grad(fc, plist, grad_outputs=g[i:i + chunk].to(fc.dtype), allow_unused=True)
        grads = [a + (0 if b is None else b.to(a.dtype)) for a, b in zip(grads, gs)]
    return float(j), grads


def tab_roll(ctx, a, B, tau):
    return lambda n, l, grad: st.tab_rollout(ctx['net'], ctx['gnet'], ctx['w'], n, l, a, B, tau, grad)


def heldout(names, out):
    ctx = oc.load_ctx(st.DEV)
    test = de.load_split(ctx, str(oc.REFS), 'test')
    bk = banks(ctx)
    res = {}
    for nm in names:
        p = json.load(open(ctl_path(nm)))
        a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device=st.DEV) for k in ('a', 'B', 'tau'))
        obj = p['objective']
        res[Path(nm).name] = dict(heldout_J_fp64mmd=j_val(ctx, tab_roll(ctx, a, B, tau), test[0], test[1], bk[obj], obj == 'mmd_patch'), objective=obj, n_test=len(test[0]), a_N=p['a'][-1])
        print(nm, res[Path(nm).name], flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1)


def strict(ctx, on):
    for m in (ctx['net'], ctx['gnet']):
        m.use_fp16 = not on
    torch.backends.cuda.matmul.allow_tf32 = not on
    torch.backends.cudnn.allow_tf32 = not on


def precheck():
    ctx = oc.load_ctx(st.DEV)
    val = de.load_split(ctx, str(oc.REFS), 'val')
    test = de.load_split(ctx, str(oc.REFS), 'test')
    bank = de.patch_bank(ctx, str(oc.REFS))
    res = {}
    A = st.make_arm(ctx, 'A4no2', N)
    ref = json.load(open(REF_CTL / f'{REF}.json'))
    res['init_J_val_default_settings'] = st.evaluate(ctx, A, val, bank, [], patch=True)['mmd']
    res['finB_val_init'] = ref['val_init']
    res['init_rel_diff'] = abs(res['init_J_val_default_settings'] - ref['val_init']) / ref['val_init']
    print(json.dumps(res), flush=True)
    strict(ctx, True)
    A = st.make_arm(ctx, 'A4no2', N, torch.float64)
    plist = A.params
    m = 256
    nz, lb = test[0][:m], test[1][:m]
    roll = lambda n, l, grad: st.tab_rollout(ctx['net'], ctx['gnet'], ctx['w'], n, l, *A.build(torch.float64), grad)
    j0, g = j_grad(ctx, roll, plist, nz, lb, bank, True)
    res['J_test256_strict'] = j0
    gen = torch.Generator().manual_seed(0)
    masks = [torch.ones_like(plist[0]), A.bmask.to(torch.float64)]
    res['fd'] = []
    for di in range(3):
        d = [torch.randn(p.shape, generator=gen, dtype=torch.float64).to(st.DEV) * mk for p, mk in zip(plist, masks)]
        nrm = math.sqrt(sum(float((x ** 2).sum()) for x in d))
        d = [x / nrm for x in d]
        ad = sum(float((gi * di_).sum()) for gi, di_ in zip(g, d))
        for h in (1e-2, 1e-3, 1e-4):
            vals = []
            for sgn in (1, -1):
                with torch.no_grad():
                    for p, x in zip(plist, d):
                        p.add_(sgn * h * x)
                vals.append(j_val(ctx, roll, nz, lb, bank, True))
                with torch.no_grad():
                    for p, x in zip(plist, d):
                        p.sub_(sgn * h * x)
            fd = (vals[0] - vals[1]) / (2 * h)
            res['fd'].append(dict(direction=di, h=h, fd=fd, autograd=ad, rel_err=abs(fd - ad) / max(abs(ad), 1e-30)))
            print(json.dumps(res['fd'][-1]), flush=True)
    json.dump(res, open(OUT / 'precheck.json', 'w'), indent=1)


def shadow(name):
    ctx = oc.load_ctx(st.DEV)
    strict(ctx, True)
    test = de.load_split(ctx, str(oc.REFS), 'test')
    bank = de.patch_bank(ctx, str(oc.REFS))
    p = json.load(open(ctl_path(name)))
    a, B, tau = (torch.tensor(p[k], dtype=torch.float64, device=st.DEV).requires_grad_(True) for k in ('a', 'B', 'tau'))
    j, (ga, gB, _) = j_grad(ctx, tab_roll(ctx, a, B, tau), [a, B, tau], test[0], test[1], bank, True)
    s0 = float(sum(p['B'][-1]))
    rowB = torch.tensor(p['B'][-1], dtype=torch.float64, device=st.DEV)
    d_i = float(ga[-1])
    d_red = float(ga[-1] - gB[-1, -1] / 80)
    d_scaled = float(ga[-1] - (gB[-1] * rowB).sum() / s0 / 80)
    res = dict(name=name, a_N=p['a'][-1], J_heldout_strict_fp32net=j, n_test=len(test[0]), dJ_daN_B_row_unchanged=d_i, dJ_daN_c1_reduced=d_red, dJ_daN_B_row_scaled=d_scaled,
               dJ_dB_N_row=[float(x) for x in gB[-1]], dJ_da=[float(x) for x in ga], note='autograd; nets fp32 TF32 off, fp64 tableau coefficients and MMD; c1_reduced = B_{N,N-1} absorbs the row-sum change')
    json.dump(res, open(OUT / 'shadow_price.json', 'w'), indent=1)
    print(json.dumps(res), flush=True)


def teacher_grid():
    return torch.cat([torch.tensor(oc.rho_sigmas(oc.TEACHER_STEPS - 1), dtype=torch.float32), torch.zeros(1)]).to(st.DEV)


@torch.no_grad()
def trunc_batch(ctx, seeds):
    """Heun-64 teacher (same arithmetic as refs_ours / oc_edm2.make_teacher_traj) stopped at each sigma: on-grid sigma_N = t_63 reuses the grid state; else the last grid state t_m >= s takes one Heun step to s. Returns {(s): (x, D(x;s))}."""
    t = teacher_grid()
    noise, labels = oc.seed_inputs(ctx['net'], seeds)
    net, gnet, w = ctx['net'], ctx['gnet'], ctx['w']
    stops = {s: int(max(i for i in range(oc.TEACHER_STEPS) if float(t[i]) >= s * (1 - 1e-5))) for s in TRUNC_SIGMAS}
    out, x = {}, noise * t[0]
    for i in range(max(stops.values()) + 1):
        dx = oc.guided(net, gnet, w, x, t[i], labels)
        for s, m in stops.items():
            if m != i:
                continue
            if abs(float(t[i]) - s) <= s * 1e-5:
                out[s] = (x.clone(), dx.clone())
            else:
                st_ = torch.tensor(s, dtype=torch.float32, device=st.DEV)
                d_cur = (x - dx) / t[i]
                xe = x + (st_ - t[i]) * d_cur
                xs = x + (st_ - t[i]) * (0.5 * d_cur + 0.5 * (xe - oc.guided(net, gnet, w, xe, st_, labels)) / st_)
                out[s] = (xs, oc.guided(net, gnet, w, xs, st_, labels))
        if i == max(stops.values()):
            break
        d_cur = (x - dx) / t[i]
        xn = x + (t[i + 1] - t[i]) * d_cur
        x = x + (t[i + 1] - t[i]) * (0.5 * d_cur + 0.5 * (xn - oc.guided(net, gnet, w, xn, t[i + 1], labels)) / t[i + 1])
    return out


def trunc(shard, batch=64):
    ctx = oc.load_ctx(st.DEV)
    per = TR_N // NSHARD_TR
    seeds = list(range(VAL_SEED + shard * per, VAL_SEED + (shard + 1) * per))
    base = ec.StreamStats()
    stats = {}
    for k in ('raw', 'den'):
        for s in TRUNC_SIGMAS:
            stats[(k, s)] = ec.StreamStats.__new__(ec.StreamStats)
            stats[(k, s)].__dict__.update(device=base.device, detectors=base.detectors, mu={m: torch.zeros_like(v) for m, v in base.mu.items()}, sigma={m: torch.zeros_like(v) for m, v in base.sigma.items()}, n=0)
    dino = {key: [] for key in stats}
    patch = {key: [] for key in stats}
    d = OUT / 'trunc'
    for i in range(0, len(seeds), batch):
        res = trunc_batch(ctx, seeds[i:i + batch])
        for s, (x, dn) in res.items():
            for k, lat in (('raw', x), ('den', dn)):
                stats[(k, s)].update(ec.decode(ctx['encoder'], lat))
                dino[(k, s)].append(ctx['feat'](lat).cpu())
                patch[(k, s)].append(ctx['feat'](lat, patch=True).cpu())
        print(f'shard {shard}: {i + batch}/{len(seeds)}', flush=True)
    for (k, s), sx in stats.items():
        sx.save(str(d / f'{k}_{s:g}_shard{shard}.npz'))
    torch.save({f'{k}_{s:g}': torch.cat(v) for (k, s), v in dino.items()}, d / f'dino_shard{shard}.pt')
    torch.save({f'{k}_{s:g}': torch.cat(v) for (k, s), v in patch.items()}, d / f'patch_shard{shard}.pt')


def trunc_merge():
    d = OUT / 'trunc'
    bank = torch.load(oc.REFS / 'bank.pt')['feats'].double().to(st.DEV)
    parts = [torch.load(d / f'dino_shard{i}.pt') for i in range(NSHARD_TR)]
    pparts = [torch.load(d / f'patch_shard{i}.pt') for i in range(NSHARD_TR)]
    pbank = torch.load(oc.REFS / 'bank_patch.pt').double().to(st.DEV)
    out = {}
    for k in ('raw', 'den'):
        for s in TRUNC_SIGMAS:
            r = ec.metrics(ec.merge_shards([d / f'{k}_{s:g}_shard{i}.npz' for i in range(NSHARD_TR)]))
            f = torch.cat([p[f'{k}_{s:g}'] for p in parts]).double().to(st.DEV)
            out[f'{k}_sigma{s:g}'] = dict(kind={'raw': 'x at sigma', 'den': 'D(x;sigma)'}[k], sigma=s, fid10k=float(r['fid']), fd_dinov2_10k=float(r['fd_dinov2']), K_dist_mmd=float(oc.mmd2(f, bank)), K_dist_mmd_patch=float(oc.mmd2(torch.cat([p[f'{k}_{s:g}'] for p in pparts]).double().to(st.DEV), pbank)), n=len(f))
            print(out[f'{k}_sigma{s:g}'], flush=True)
    json.dump(dict(teacher=oc.TEACHER, seeds=f'{VAL_SEED}-{VAL_SEED + TR_N - 1}', note='stopping sigma off the 64-step grid: last grid state t_m >= s then one Heun step to s; K_dist_mmd_patch = same on [CLS ; mean patch] (each half L2-normalised, d=1536) vs refs_ours/bank_patch.pt (FINAL B objective); K_dist = oc.mmd2 (cubic KID kernel /d) in fp64 on DINOv2-B CLS vs refs_ours/bank.pt feats', rows=out), open(d / 'results.json', 'w'), indent=1)


def collect():
    def load(p):
        return json.load(open(p)) if Path(p).exists() else None
    fid = {}
    if RES.exists():
        for l in open(RES):
            if l.strip():
                r = json.loads(l)
                fid[r['method']] = r
    hj = {}
    for p in (OUT / 'heldout').glob('*.json'):
        hj.update(load(p))
    ref_J = load(EDM / 'heldout_J.json') or {}
    f10 = lambda m: {k: fid[m][k] for k in ('fid', 'fd_dinov2')} if m in fid else None
    out = dict(precheck=load(OUT / 'precheck.json'), shadow_price=load(OUT / 'shadow_price.json'), truncation=load(OUT / 'trunc' / 'results.json'),
               reference=dict(name=REF, heldout_J_existing_fp32={v: ref_J.get(f'ours_{REF}_{v}_50k', {}).get('heldout_J') for v in ('ema', 'final')},
                              heldout_J_fp64mmd={v: hj.get(f'{REF}_{v}.json', hj.get(f'{REF}_{v}')) for v in ('ema', 'final')}, val_fid10k_ema=f10(f'ours_{REF}_ema_val10k')),
               reoptimised={}, endpoint_only={})
    for v in AN:
        nm = f'sigN_a{tag(v)}_s{SEED}'
        c = load(CTL / f'{nm}_ema.json')
        cf = load(CTL / f'{nm}_final.json')
        out['reoptimised'][str(v)] = dict(a_N_fixed=v, heldout_J={x: hj.get(f'{nm}_{x}') for x in ('ema', 'final')}, val_fid10k_ema=f10(f'ours_{nm}_ema_val10k'),
                                          final_a_ema=c and c['a'], B_ema=c and c['B'], tau_ema=c and c['tau'], final_a_final=cf and cf['a'], B_final=cf and cf['B'],
                                          val_init=c and c['val_init'], val_best=c and c['val_best'], iters=c and c['iters'])
    for v in AN:
        out['endpoint_only'][str(v)] = {kind: dict(heldout_J=hj.get(f'sigN_ep{kind}_a{tag(v)}'), val_fid10k=f10(f'ours_sigN_ep{kind}_a{tag(v)}_val10k')) for kind in ('i', 'ii')}
    json.dump(out, open(OUT / 'results.json', 'w'), indent=1)
    print('written', flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['submit', 'precheck', 'heldout', 'shadow', 'trunc', 'trunc_merge', 'collect'])
    pa.add_argument('--names')
    pa.add_argument('--name')
    pa.add_argument('--out')
    pa.add_argument('--shard', type=int)
    a = pa.parse_args()
    if a.cmd == 'heldout':
        heldout(a.names.split(','), a.out)
    elif a.cmd == 'shadow':
        shadow(a.name)
    elif a.cmd == 'trunc':
        trunc(a.shard)
    else:
        dict(submit=submit, precheck=precheck, trunc_merge=trunc_merge, collect=collect)[a.cmd]()


if __name__ == '__main__':
    main()
