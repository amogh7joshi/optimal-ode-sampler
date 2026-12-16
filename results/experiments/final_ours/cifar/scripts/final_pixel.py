"""FINAL ours on the EDM pixel nets (CIFAR-10 32, FFHQ-64, AFHQv2-64; DS env var = cifar10 | ffhq | afhqv2): port of edm2_img512/structure/scripts/structure.py arm A4no2.
Tableau (unit noise z): u_k = a_k z + sum_{j<k} B_kj D_j, D_k = net(u_k; a_k) (c3 tau = a), y = a_N z + sum_j B_Nj D_j; a_0 = 80 fixed, free log a_1..a_N (a_N = sigma_N free, init 0.002),
c1 sum_j B_kj = 1 - a_k/80 (B_{k,k-1} eliminated). Init = DDIM on the EDM rho-7 grid (oc_edm.rollout conventions: x_0 = 80 z, output x at sigma_N, no final denoise).
FINAL A: cost design_edm.mmd2 (cubic/768) on L2-normalised DINOv2-B CLS (design_edm.dino_feats) vs refs/<ds>/bank.pt; FINAL B: [CLS ; mean patch token], each half L2-normalised (/1536).
Recipe as ctl_ddim_mmd: mb 32, 1500 s, Adam lr 0.05 (log a) / 0.02 (B), val every 10 its; saves _final (last iterate), _ema (EMA 0.95), and best-on-val (logged only).
CLI: gate | design | eval | select | report | submit."""
import argparse
import importlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

OC = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(OC / 'edm_cifar' / 'scripts'))
sys.path.insert(0, str(OC / 'edm_ffhq_afhq' / 'scripts'))
DS = os.environ.get('DS', 'cifar10')
if DS != 'cifar10':
    importlib.import_module('ffq')
import edm_common as ec  # noqa: E402
import oc_edm  # noqa: E402
import design_edm as dsn  # noqa: E402
import dino_metric  # noqa: E402

ROOT = '/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments'
DEV = 'cuda'
OUT = OC / 'final_ours' / dict(cifar10='cifar', ffhq='ffhq', afhqv2='afhq')[DS]
CTL = OUT / 'controls'
RES = OUT / 'results.jsonl'
REFS = OC / 'edm_cifar' / 'refs' if DS == 'cifar10' else OC / 'edm_ffhq_afhq' / 'refs' / DS
PY = '/scratch/gpfs/FHEIDE/AJOSHI/.conda/envs/worldflow/bin/python -I'
ME = 'final_ours/cifar/scripts/final_pixel.py'
SMAX = ec.SIGMA_MAX
NS, SEEDS = (4, 6), (123, 124, 125)
CANDS = dict(A='mmd', B='mmd_patch')
VAL_SEED, VAL_N = 9000000, 10000


def name_of(c, n, s):
    return f'fin{c}_N{n}_s{s}'


def ddim_tableau(n):
    """DDIM on the sigma grid the headline ctl_ddim init uses (oc_edm.init_params('ddim') -> sigmas_from_w), float64."""
    w0, _ = oc_edm.init_params('ddim', n)
    s = oc_edm.sigmas_from_w(torch.tensor(w0, dtype=torch.float64)).numpy()
    B = np.zeros((n + 1, n))
    for k in range(n):
        r = s[k + 1] / s[k]
        B[k + 1] = r * B[k]
        B[k + 1, k] = 1 - r
    return s, B


def tab_rollout(net, z, a, B, grad=False):
    D = []
    n = B.shape[1]
    for k in range(n):
        u = a[k] * z
        for j in range(k):
            u = u + B[k, j] * D[j]
        D.append(checkpoint(oc_edm.denoise, net, u, a[k], use_reentrant=False) if grad else oc_edm.denoise(net, u, a[k]))
    y = a[-1] * z
    for j in range(n):
        y = y + B[-1, j] * D[j]
    return y


class Tableau:
    """A4no2: free log a_1..a_N and B strictly lower with B_{k,k-1} eliminated by c1."""

    def __init__(self, a, B, dtype=torch.float32, lr_h=0.05, lr_c=0.02):
        n = B.shape[1]
        self.n = n
        self.la = torch.tensor(np.log(a[1:]), dtype=dtype, device=DEV).requires_grad_(True)
        self.sub = torch.zeros(n + 1, n, dtype=dtype, device=DEV)
        for k in range(1, n + 1):
            self.sub[k, k - 1] = 1.0
        self.bmask = torch.tril(torch.ones(n + 1, n, dtype=dtype, device=DEV), -1) - self.sub
        self.Bf = (torch.tensor(B, dtype=dtype, device=DEV) * self.bmask).requires_grad_(True)
        self.params = [self.la, self.Bf]
        self.groups = [{'params': [self.la], 'lr': lr_h}, {'params': [self.Bf], 'lr': lr_c}]
        self.n_free = int(self.la.numel() + self.bmask.sum().item())

    def build(self, dtype=torch.float32):
        a = torch.cat([torch.full((1,), SMAX, dtype=dtype, device=DEV), self.la.to(dtype).exp()])
        B = self.Bf.to(dtype) * self.bmask.to(dtype)
        return a, B + self.sub.to(dtype) * ((1 - a / SMAX) - B.sum(1)).unsqueeze(1)

    def rollout(self, net, z, grad=False):
        a, B = self.build()
        return tab_rollout(net, z, a, B, grad)

    def tableau(self, vals=None):
        cur = [p.detach().clone() for p in self.params]
        with torch.no_grad():
            if vals is not None:
                for p, v in zip(self.params, vals):
                    p.copy_(v)
            out = [v.cpu().numpy() for v in self.build(torch.float64)]
            for p, v in zip(self.params, cur):
                p.copy_(v)
        return out


def feats(dino, x, patch=False):
    if not patch:
        return dsn.dino_feats(dino, x)
    img = ((x + 1) / 2).clamp(0, 1)
    img = F.interpolate(img, size=(224, 224), mode='bicubic', antialias=True, align_corners=False)
    img = (img - dsn.MEAN.to(img.device)) / dsn.STD.to(img.device)
    out = dino.forward_features(img)
    return torch.cat([F.normalize(out['x_norm_clstoken'].float(), dim=-1), F.normalize(out['x_norm_patchtokens'].float().mean(1), dim=-1)], dim=-1)


@torch.no_grad()
def feats_nograd(dino, x, patch=False, chunk=100):
    return torch.cat([feats(dino, x[i:i + chunk], patch) for i in range(0, len(x), chunk)])


@torch.no_grad()
def val_mmd(net, dino, T, noise, bank, patch, batch=256):
    z = torch.cat([T.rollout(net, noise[i:i + batch]) for i in range(0, len(noise), batch)])
    return float(dsn.mmd2(feats_nograd(dino, z, patch), bank))


def load_net():
    net = ec.load_net()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def write_ctl(res, tag, tab, ctl_dir):
    a, B = tab
    json.dump(dict(res, name=f"{res['name']}_{tag}", method=f"{res['method']}_{tag}", variant=tag, a=a.tolist(), B=B.tolist(), sigma_N=float(a[-1])), open(Path(ctl_dir) / f"{res['name']}_{tag}.json", 'w'), indent=1)


def design(c, n, seed, budget_s=1500.0, mb=32, val_every=10, ema_decay=0.95, ctl_dir=CTL, results=RES, eval_n=VAL_N, name=None):
    t_start = time.time()
    name = name or name_of(c, n, seed)
    patch = CANDS[c] == 'mmd_patch'
    torch.manual_seed(seed)
    net = load_net()
    dino = dsn.load_dino('dino')
    cal, val = torch.load(REFS / 'calib.pt'), torch.load(REFS / 'val.pt')
    noise, vn = cal['noise'].to(DEV), val['noise'].to(DEV)
    bank = feats_nograd(dino, torch.load(REFS / 'bank.pt')['ref'].to(DEV), patch)
    T = Tableau(*ddim_tableau(n))
    opt = torch.optim.Adam(T.groups)
    v0 = val_mmd(net, dino, T, vn, bank, patch)
    norm = max(abs(v0), 1e-12)
    best, ema, log = (v0, [p.detach().clone() for p in T.params], 0), None, [(0, None, v0)]
    gen = torch.Generator(device=DEV).manual_seed(seed)
    t0, it = time.time(), 0
    while time.time() - t0 < budget_s:
        idx = torch.randint(len(noise), (mb,), generator=gen, device=DEV)
        opt.zero_grad(set_to_none=True)
        z = T.rollout(net, noise[idx], grad=True)
        loss = dsn.mmd2(checkpoint(feats, dino, z, patch, use_reentrant=False), bank) / norm
        loss.backward()
        opt.step()
        cur = [p.detach().clone() for p in T.params]
        ema = cur if ema is None else [ema_decay * e + (1 - ema_decay) * v for e, v in zip(ema, cur)]
        it += 1
        if it % val_every == 0 or time.time() - t0 >= budget_s:
            v = val_mmd(net, dino, T, vn, bank, patch)
            log.append((it, float(loss), v))
            if v < best[0]:
                best = (v, cur, it)
            if it % (10 * val_every) == 0:
                print(f'{name} it={it} loss={float(loss):.4f} val mmd={v:.6g} {time.time() - t0:.0f}s', flush=True)
    gpu_min = (time.time() - t_start) / 60
    res = dict(name=name, method=f'ours_{name}', dataset=DS, cand=c, objective=CANDS[c], arm='A4no2', constraints=[1, 3], n=n, seed=seed, init='ddim (EDM rho-7) tableau', mb=mb,
               lr=[0.05, 0.02], budget_s=budget_s, iters=it, best_it=best[2], val_init=v0, val_best=best[0], ema_decay=ema_decay, n_free=T.n_free, gpu_min=gpu_min, refs_dir=str(REFS), log=log)
    Path(ctl_dir).mkdir(parents=True, exist_ok=True)
    json.dump(dict(res, a=T.tableau(best[1])[0].tolist(), B=T.tableau(best[1])[1].tolist(), variant='best'), open(Path(ctl_dir) / f'{name}.json', 'w'), indent=1)
    write_ctl(res, 'final', T.tableau(), ctl_dir)
    write_ctl(res, 'ema', T.tableau(ema), ctl_dir)
    print(f"{name} iters={it} best_it={best[2]} val {v0:.6g}->{best[0]:.6g} sigma_N final={T.tableau()[0][-1]:.4f} ema={T.tableau(ema)[0][-1]:.4f} gpu_min={gpu_min:.1f}", flush=True)
    del dino
    evaluate([f'{name}_ema'], eval_n, VAL_SEED, '_val10k', ctl_dir, results, net)


def evaluate(ctls, num, seed_start, suffix, ctl_dir=CTL, results=RES, net=None):
    net = net or load_net()
    for ctl in ctls:
        p = json.load(open(Path(ctl_dir) / f'{ctl}.json'))
        a, B = (torch.tensor(p[k], dtype=torch.float32, device=DEV) for k in ('a', 'B'))
        t0 = time.time()
        with torch.no_grad():
            imgs = ec.gen(lambda nt, x: tab_rollout(nt, x, a, B), net, list(range(seed_start, seed_start + num)), 1000 if DS == 'cifar10' else 250)
        f = ec.fid(imgs)
        ec.log_result(results, dataset=DS, method=p['method'] + suffix, nfe=p['n'], fid=f, n=num, seeds=f'{seed_start}-{seed_start + num - 1}', variant=p['variant'], cand=p['cand'],
                      objective=p['objective'], seed=p['seed'], sigma_N=p['sigma_N'], a=p['a'], source='ours (FINAL, A4no2 tableau)', control=str(Path(ctl_dir) / f'{ctl}.json'),
                      code='final_ours/cifar/scripts/final_pixel.py; ec.gen + ec.fid (EDM inception, dataset ref npz)')
        print(f'{ctl}{suffix} fid={f:.3f} n={num} {time.time() - t0:.0f}s', flush=True)


def gate():
    """fp32, TF32 off: initial tableau rollout == headline DDIM rollout (oc_edm.rollout on sigmas_from_w(w0), C = 0), rel L2 < 1e-5; finite grads both costs; 15 s end-to-end design per candidate."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = load_net()
    z = torch.load(REFS / 'val.pt')['noise'][:64].to(DEV)
    res = {}
    for n in NS:
        w0, C0 = oc_edm.init_params('ddim', n)
        with torch.no_grad():
            ref = oc_edm.rollout(net, z, oc_edm.sigmas_from_w(torch.tensor(w0, dtype=torch.float32, device=DEV)), torch.tensor(C0, dtype=torch.float32, device=DEV))
            T = Tableau(*ddim_tableau(n), torch.float64)
            y = T.rollout(net, z)
        res[f'N{n}'] = dict(init_rel=float((y - ref).norm() / ref.norm()), a=T.tableau()[0].tolist())
        print(json.dumps({f'N{n}': res[f'N{n}']}), flush=True)
    dino = dsn.load_dino('dino')
    bref = torch.load(REFS / 'bank.pt')['ref'][:256].to(DEV)
    for c, obj in CANDS.items():
        patch = obj == 'mmd_patch'
        T = Tableau(*ddim_tableau(4))
        dsn.mmd2(checkpoint(feats, dino, T.rollout(net, z[:8], grad=True), patch, use_reentrant=False), feats_nograd(dino, bref, patch)).backward()
        g = [p.grad for p in T.params]
        res[f'grad_{c}'] = dict(finite=all(bool(torch.isfinite(x).all()) for x in g), norms=[float(x.norm()) for x in g], dlogaN=float(g[0][-1]))
        print(json.dumps({f'grad_{c}': res[f'grad_{c}']}), flush=True)
    del dino
    tmp = OUT / 'gate_tmp'
    for c in CANDS:
        design(c, 4, 123, budget_s=15.0, ctl_dir=tmp, results=tmp / 'r.jsonl', eval_n=1000, name=f'gate{c}')
        res[f'e2e_{c}'] = [json.loads(l)['fid'] for l in open(tmp / 'r.jsonl')][-1]
    for f in tmp.glob('*'):
        f.unlink()
    tmp.rmdir()
    res['pass'] = all(res[f'N{n}']['init_rel'] < 1e-5 for n in NS) and all(res[f'grad_{c}']['finite'] for c in CANDS)
    json.dump(res, open(OUT / 'gate.json', 'w'), indent=1)
    print('GATE', 'PASS' if res['pass'] else 'FAIL', flush=True)
    if not res['pass']:
        sys.exit(1)


def dino_eval(ctls, num=50000, seed_start=0, ctl_dir=CTL, results=RES):
    net = load_net()
    for ctl in ctls:
        p = json.load(open(Path(ctl_dir) / f'{ctl}.json'))
        a, B = (torch.tensor(p[k], dtype=torch.float32, device=DEV) for k in ('a', 'B'))
        t0 = time.time()
        with torch.no_grad():
            imgs = ec.gen(lambda nt, x: tab_rollout(nt, x, a, B), net, list(range(seed_start, seed_start + num)), 1000 if DS == 'cifar10' else 250)
        f, d = dino_metric.score(imgs, DS, ec)
        ec.log_result(results, dataset=DS, method=p['method'] + '_50k_dino', nfe=p['n'], fid=f, fd_dinov2=d, n=num, seeds=f'{seed_start}-{seed_start + num - 1}', variant=p['variant'], cand=p['cand'],
                      objective=p['objective'], seed=p['seed'], sigma_N=p['sigma_N'], a=p['a'], source='ours (FINAL, A4no2 tableau)', control=str(Path(ctl_dir) / f'{ctl}.json'),
                      code='final_ours/cifar/scripts/final_pixel.py dino; edm_cifar/scripts/dino_metric.py (FID EDM inception + FD-DINOv2 ViT-L/14, one pass)')
        print(f'{ctl} fid={f:.3f} fd_dinov2={d:.3f} n={num} {time.time() - t0:.0f}s', flush=True)


def sbatch(name, minutes, cmd, dep=None, gpu=True):
    log = OUT / 'logs' / f'{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=32G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}', '--nice=0',
            f'--job-name={OUT.name}_{name}', f'--output={log}', f'--error={log}', '--kill-on-invalid-dep=yes'] + (['--gres=gpu:1'] if gpu else [])
    if dep:
        args.append(f'--dependency={dep}')
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DS={DS} && {PY} {ME} {cmd}']
    env = {k: v for k, v in os.environ.items() if not k.startswith('SLURM_') or k == 'SLURM_CONF'}
    return subprocess.run(args, check=True, capture_output=True, text=True, env=env).stdout.strip()


def submit():
    g = sbatch('gate', 10, 'gate')
    lines, des = [f'gate {g}'], []
    for c in CANDS:
        for n in NS:
            for s in SEEDS:
                d = sbatch(name_of(c, n, s), 40, f'design --cand {c} --n {n} --seed {s}', f'afterok:{g}')
                des.append(d)
                lines.append(f'{name_of(c, n, s)}: design+ema_val10k {d}')
    sel = sbatch('select', 66, 'select', 'afterok:' + ':'.join(des), gpu=False)
    lines.append(f'select (submits winner 50k + report) {sel}')
    (OUT / 'jobs.txt').write_text('\n'.join(lines) + '\nall: ' + ' '.join([g] + des + [sel]) + '\n')
    print('\n'.join(lines))


def rows():
    return [json.loads(l) for l in open(RES) if l.strip()] if RES.exists() else []


def select():
    fid = {r['method']: r['fid'] for r in rows()}
    score = {c: [fid.get(f'ours_{name_of(c, n, s)}_ema_val10k') for n in NS for s in SEEDS] for c in CANDS}
    assert all(v is not None for c in CANDS for v in score[c]), score
    mean = {c: float(np.mean(v)) for c, v in score.items()}
    win = min(mean, key=mean.get)
    sel = dict(rule='mean over seeds 123/124/125 and N4/N6 of FID-10k (seeds 9000000-9009999) of the _ema iterate; lower wins', mean_fid10k_ema=mean, winner=win, decided_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    json.dump(sel, open(OUT / 'selection.json', 'w'), indent=1)
    print(json.dumps(sel), flush=True)
    ids, lines = [], [f'selected {win} ({mean})']
    for n in NS:
        for s in SEEDS:
            nm = name_of(win, n, s)
            j = sbatch(f'{nm}_50k', 35, f'eval --ctls {nm}_final,{nm}_ema --num 50000 --seed-start 0 --suffix _50k')
            ids.append(j)
            lines.append(f'{nm} final+ema 50k: {j}')
    rep = sbatch('report', 66, 'report', 'afterany:' + ':'.join(ids), gpu=False)
    with open(OUT / 'jobs.txt', 'a') as f:
        f.write('\n'.join(lines + [f'report {rep}']) + '\nselect-stage: ' + ' '.join(ids + [rep]) + '\n')
    report()


def report():
    R = {r['method']: r for r in rows()}
    sel = json.load(open(OUT / 'selection.json')) if (OUT / 'selection.json').exists() else {}
    lines = ['| cand | N | seed | sigma_N final | sigma_N ema | FID-10k val (ema) | FID-50k final | FID-50k ema |', '|' + '---|' * 8]
    f = lambda r: f"{r['fid']:.3f}" if r else '-'
    for c in CANDS:
        for n in NS:
            for s in SEEDS:
                nm = name_of(c, n, s)
                aN = {v: json.load(open(CTL / f'{nm}_{v}.json'))['sigma_N'] if (CTL / f'{nm}_{v}.json').exists() else None for v in ('final', 'ema')}
                sN = lambda v: f'{aN[v]:.4f}' if aN[v] is not None else '-'
                lines.append(f"| {c} | {n} | {s} | {sN('final')} | {sN('ema')} | {f(R.get(f'ours_{nm}_ema_val10k'))} | {f(R.get(f'ours_{nm}_final_50k'))} | {f(R.get(f'ours_{nm}_ema_50k'))} |")
    txt = '\n'.join(lines) + f'\n\nSelection: {json.dumps(sel)}\n'
    rd = (OUT / 'README.md').read_text().split('<!-- results -->')[0]
    (OUT / 'README.md').write_text(rd + '<!-- results -->\n## Results (auto, final_pixel.py report)\n' + txt)
    print(txt, flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['gate', 'design', 'eval', 'select', 'report', 'submit', 'dino'])
    pa.add_argument('--cand', choices=list(CANDS))
    pa.add_argument('--n', type=int)
    pa.add_argument('--seed', type=int, default=123)
    pa.add_argument('--ctls', default='')
    pa.add_argument('--num', type=int, default=50000)
    pa.add_argument('--seed-start', type=int, default=0)
    pa.add_argument('--suffix', default='')
    a = pa.parse_args()
    if a.cmd == 'design':
        design(a.cand, a.n, a.seed)
    elif a.cmd == 'eval':
        evaluate(a.ctls.split(','), a.num, a.seed_start, a.suffix)
    elif a.cmd == 'dino':
        dino_eval(a.ctls.split(','), a.num, a.seed_start)
    else:
        dict(gate=gate, select=select, report=report, submit=submit)[a.cmd]()


if __name__ == '__main__':
    main()
