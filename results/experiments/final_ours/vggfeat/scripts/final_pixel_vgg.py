"""FINAL pixel recipe (final_pixel.py cand A, cubic MMD vs refs bank) with the feature net swapped to VGG16-native (fnet.vgg16_lpips, native res, 5 taps, L2-normalised).
Only the feature net changes. CLI: gradcheck | design --n --seed | merge | submit. DS env var = cifar10 | ffhq | afhqv2."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F

OC = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(OC / 'final_ours' / 'cifar' / 'scripts'))
sys.path.insert(0, str(OC / 'consolidated' / 'regularity_fnet' / 'scripts'))
import final_pixel as fp  # noqa: E402
import fnet  # noqa: E402

DS, DEV, ROOT = fp.DS, fp.DEV, fp.ROOT
OUT = OC / 'final_ours' / 'vggfeat'
CTL, RES, FEATS = OUT / 'controls', OUT / 'results.jsonl', OUT / 'feats'
DEADLINE = '2026-12-10T21:00:00'
ME = 'final_ours/vggfeat/scripts/final_pixel_vgg.py'
DSDIR = dict(cifar10='cifar', ffhq='ffhq', afhqv2='afhq')
PHI = fnet.make_vgg(DEV) if torch.cuda.is_available() else None
fp.dsn.load_dino = lambda feat='dino': PHI
fp.feats = lambda dino, x, patch=False: dino(x)
fp.evaluate = lambda *a, **k: None


def name_of(n, s):
    return f'vgg_N{n}_s{s}'


def sqrtm_fd(mu1, s1, mu2, s2):
    r, _ = scipy.linalg.sqrtm(s1 @ s2, disp=False)
    return float(np.square(mu1 - mu2).sum() + np.trace(s1 + s2 - 2 * np.real(r)))


@torch.no_grad()
def dino_stats(imgs, batch=250):
    net = torch.hub.load(fp.dsn.DINOV2_HUB_DIR, 'dinov2_vitl14', source='local', pretrained=True).to(DEV).eval()
    mu, sig = torch.zeros(1024, dtype=torch.float64, device=DEV), torch.zeros(1024, 1024, dtype=torch.float64, device=DEV)
    for i in range(0, len(imgs), batch):
        x = torch.from_numpy(imgs[i:i + batch]).permute(0, 3, 1, 2).to(DEV).float() / 255
        x = F.interpolate(x, size=(224, 224), mode='bicubic', antialias=True, align_corners=False).clamp(0, 1)
        f = net((x - fnet.IMAGENET[0].to(DEV)) / fnet.IMAGENET[1].to(DEV)).double()
        mu += f.sum(0)
        sig += f.T @ f
    mu /= len(imgs)
    return mu.cpu().numpy(), (sig.cpu().numpy() - len(imgs) * np.outer(mu.cpu().numpy(), mu.cpu().numpy())) / (len(imgs) - 1)


def ref_dino_stats():
    for p in sorted((OC / 'final_ours' / DSDIR[DS] / 'refs_dino').glob('*.npz')) if (OC / 'final_ours' / DSDIR[DS] / 'refs_dino').exists() else []:
        z = np.load(p)
        if 'mu' in z and 'sigma' in z:
            return z['mu'], z['sigma'], str(p)
    return None


def evaluate(ctls, num=50000):
    net = fp.load_net()
    for ctl in ctls:
        p = json.load(open(CTL / f'{ctl}.json'))
        a, B = (torch.tensor(p[k], dtype=torch.float32, device=DEV) for k in ('a', 'B'))
        t0 = time.time()
        with torch.no_grad():
            imgs = fp.ec.gen(lambda nt, x: fp.tab_rollout(nt, x, a, B), net, list(range(num)), 1000 if DS == 'cifar10' else 250)
        f = fp.ec.fid(imgs)
        mu, sig = dino_stats(imgs)
        np.savez(FEATS / f'{ctl}_dinoL_stats.npz', mu=mu, sigma=sig)
        ref = ref_dino_stats()
        fd = sqrtm_fd(mu, sig, ref[0], ref[1]) if ref else None
        fp.ec.log_result(RES, dataset=DS, method=p['method'] + '_50k', nfe=p['n'], fid=f, fd_dinov2=fd, fd_ref=ref[2] if ref else None, n=num, seeds=f'0-{num - 1}', variant=p['variant'], seed=p['seed'],
                         sigma_N=p['sigma_N'], feature_net='vgg16_lpips_native', control=str(CTL / f'{ctl}.json'), dino_stats=str(FEATS / f'{ctl}_dinoL_stats.npz'),
                         code='final_ours/vggfeat/scripts/final_pixel_vgg.py')
        print(f'{ctl} fid={f:.3f} fd_dinov2={fd} {time.time() - t0:.0f}s', flush=True)


def cost(T, net, z, bank, grad=True):
    y = T.rollout(net, z, grad=grad)
    return fp.dsn.mmd2(PHI(y), bank)


def flat(ps):
    return torch.cat([p.reshape(-1) for p in ps])


def gradcheck():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = fp.load_net()
    noise = torch.load(fp.REFS / 'calib.pt')['noise'][:500].to(DEV)
    bank = fnet.feats_nograd(PHI, torch.load(fp.REFS / 'bank.pt')['ref'].to(DEV))
    gs = []
    for h in (noise[:250], noise[250:]):
        T = fp.Tableau(*fp.ddim_tableau(4))
        cost(T, net, h, bank).backward()
        gs.append(flat([p.grad * (m if p is T.Bf else 1) for p, m in zip(T.params, (1, T.bmask))]))
    g1, g2 = gs
    g = (g1 + g2) / 2
    res = dict(dataset=DS, feature_net='vgg16_lpips_native', n=4, calib_halves=250, finite=bool(torch.isfinite(g).all()), grad_norm=float(g.norm()), grad_se=float((g1 - g2).norm() / 2 / g.norm()), cos_g1_g2=float(F.cosine_similarity(g1, g2, dim=0)))
    T = fp.Tableau(*fp.ddim_tableau(4))
    h = noise[:250]
    cost(T, net, h, bank).backward()
    ga = flat([T.la.grad, T.Bf.grad * T.bmask])
    gen = torch.Generator().manual_seed(0)
    fd = []
    for d in range(3):
        dla, dB = torch.randn(T.la.shape, generator=gen).to(DEV), torch.randn(T.Bf.shape, generator=gen).to(DEV) * T.bmask
        nrm = torch.sqrt(dla.pow(2).sum() + dB.pow(2).sum())
        dla, dB = dla / nrm, dB / nrm
        la0, B0 = T.la.detach().clone(), T.Bf.detach().clone()
        row = dict(autograd=float(ga @ torch.cat([dla.reshape(-1), dB.reshape(-1)])))
        for eps in (1e-2, 3e-3):
            v = []
            for sgn in (1, -1):
                with torch.no_grad():
                    T.la.copy_(la0 + sgn * eps * dla)
                    T.Bf.copy_(B0 + sgn * eps * dB)
                    v.append(float(cost(T, net, h, bank, grad=False)))
            row[f'fd_eps{eps}'] = (v[0] - v[1]) / (2 * eps)
            row[f'rel_err_eps{eps}'] = abs(row[f'fd_eps{eps}'] - row['autograd']) / max(abs(row['autograd']), 1e-12)
        with torch.no_grad():
            T.la.copy_(la0)
            T.Bf.copy_(B0)
        fd.append(row)
    res['fd_check'] = fd
    json.dump(res, open(OUT / f'gradcheck_{DS}.json', 'w'), indent=1)
    print(json.dumps(res), flush=True)


def merge():
    json.dump({d: json.load(open(OUT / f'gradcheck_{d}.json')) for d in DSDIR if (OUT / f'gradcheck_{d}.json').exists()}, open(OUT / 'gradcheck.json', 'w'), indent=1)


def design(n, seed):
    name = name_of(n, seed)
    fp.design('A', n, seed, ctl_dir=CTL, results=RES, name=name)
    for v in ('final', 'ema'):
        p = json.load(open(CTL / f'{name}_{v}.json'))
        p['method'] = f'ours_{name}_{v}'
        json.dump(p, open(CTL / f'{name}_{v}.json', 'w'))
    evaluate([f'{name}_final', f'{name}_ema'])


def sbatch(ds, name, minutes, cmd, dep=None, gpu=True):
    log = OUT / 'logs' / f'{ds}_{name}.log'
    args = ['sbatch', '--parsable', '-A', 'fheide', '--mem=48G', '--cpus-per-task=8', '--exclude=tiger-g06c1g4', f'--time={int(minutes)}', '--nice=0',
            f'--job-name=vgg_{ds}_{name}', f'--output={log}', f'--error={log}', '--kill-on-invalid-dep=yes'] + (['--gres=gpu:1'] if gpu else [])
    if dep:
        args.append(f'--dependency={dep}')
    args += ['--wrap', f'cd {ROOT} && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DS={ds} && {fp.PY} {ME} {cmd}']
    env = {k: v for k, v in os.environ.items() if not k.startswith('SLURM_') or k == 'SLURM_CONF'}
    return subprocess.run(args, check=True, capture_output=True, text=True, env=env).stdout.strip()


def submit():
    gc = {ds: sbatch(ds, 'gradcheck', 30, 'gradcheck') for ds in DSDIR}
    dep = 'afterok:' + ':'.join(gc.values())
    lines = [f'gradcheck {ds} {j}' for ds, j in gc.items()]
    mg = sbatch('all', 'merge', 10, 'merge', 'afterany:' + ':'.join(gc.values()), gpu=False)
    lines.append(f'merge {mg}')
    for ds in DSDIR:
        for n in (4, 6):
            for s in (123, 124, 125):
                j = sbatch(ds, name_of(n, s), 90 if ds == 'cifar10' else 150, f'design --n {n} --seed {s}', dep)
                lines.append(f'{ds} {name_of(n, s)} {j}')
    (OUT / 'jobs.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['gradcheck', 'design', 'merge', 'submit'])
    pa.add_argument('--n', type=int)
    pa.add_argument('--seed', type=int, default=123)
    a = pa.parse_args()
    design(a.n, a.seed) if a.cmd == 'design' else dict(gradcheck=gradcheck, merge=merge, submit=submit)[a.cmd]()
