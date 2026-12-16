"""Regenerates 5k samples (seeds/noise indices 0-4999 of each model's 50k set) per classical arm and scores them: MMD2 / FD of DINOv2-B CLS vs the model's teacher bank, and FID-5k with the model's evaluator."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')
os.environ['SIT_GUIDANCE'] = 'g1375c4'
R = '.'
O = Path(f'{R}/consolidated/rank_agreement')
for p in ('results/experiments/sit_xl2/scripts', 'results/experiments/sit_xl2/bench/scripts', 'results/experiments/sit_xl2/protocol_audit/scripts', 'results/experiments/sit_xl2/adm_eval/scripts', 'results/experiments/sit_xl2/sota/scripts', 'results/experiments/sit_xl2/distribution/scripts',
          'results/experiments/flowdcn/scripts', 'results/experiments/dit_xl2/scripts', 'results/experiments/edm_cifar/scripts', 'results/experiments/edm_ffhq_afhq/scripts', 'results/experiments/edm2_img512/scripts'):
    sys.path.append(f'{R}/{p}')

import numpy as np
import torch

DEV = 'cuda'
ADM_REF = f'{R}/sit_xl2/ckpt/VIRTUAL_imagenet256_labeled.npz'
DS_NAMES = dict(ffhq='ffhq', afhq='afhqv2')
BATCH = 125


def mmd2_f64(a, b):
    a, b = a.double().to(DEV), b.double().to(DEV)
    d = a.shape[1]
    kaa, kbb, kab = (a @ a.T / d + 1) ** 3, (b @ b.T / d + 1) ** 3, (a @ b.T / d + 1) ** 3
    n, m = len(a), len(b)
    return float((kaa.sum() - kaa.diagonal().sum()) / (n * (n - 1)) + (kbb.sum() - kbb.diagonal().sum()) / (m * (m - 1)) - 2 * kab.mean())


def frechet(a, b):
    a, b = a.double().cpu().numpy(), b.double().cpu().numpy()
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    tr = np.sqrt(np.clip(np.linalg.eigvals(s1 @ s2).real, 0, None)).sum()
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr)


def lpt_split(items, nparts, part):
    loads, bins = [0.0] * nparts, [[] for _ in range(nparts)]
    for it in sorted(items, key=lambda i: -(i['n'] + 3)):
        j = loads.index(min(loads))
        loads[j] += it['n'] + 3
        bins[j].append(it)
    return bins[part]


class Adm:
    """Lazy ADM-evaluator FID vs the ImageNet-256 reference stats (TF imported on first use)."""

    def __init__(self):
        self.ev = None

    def fid(self, imgs_nchw):
        from adm_common import adm_activations, evaluator, make_evaluator
        if self.ev is None:
            self.ev = make_evaluator()
            z = np.load(ADM_REF)
            self.ref = evaluator.FIDStatistics(z['mu'], z['sigma'])
        pool, _, _ = adm_activations(self.ev, imgs_nchw.permute(0, 2, 3, 1).numpy())
        return float(evaluator.FIDStatistics(pool.mean(0), np.cov(pool, rowvar=False)).frechet_distance(self.ref))


def dino_of_uint8(dino, imgs):
    from dist_common import dino_feats
    return torch.cat([dino_feats(dino, imgs[i:i + 100].to(DEV).float() / 255) for i in range(0, len(imgs), 100)]).cpu()


class SitLike:
    def __init__(self, model, n):
        from dist_common import bank_feats, load_dino
        from sit_common import decode, load_vae, make_pairs
        import gen_arm as ga
        self.ga, self.decode, self.n = ga, decode, n
        self.dino = load_dino()
        self.vae = load_vae()
        if model == 'results/experiments/flowdcn':
            import flowdcn_common as fc
            import gen_arm_fdcn  # noqa: F401  patches gen_arm.guided / ROOT to FlowDCN
            self.net, self.cfg = fc.load_model(), 1.375
            self.bank = torch.cat([torch.load(f'{R}/flowdcn/controlled/bank_part{h}.pt') for h in (0, 1)])
        else:
            from sit_common import load_model
            self.net, self.cfg = load_model(), 1.375
            self.bank = bank_feats(self.dino).cpu()
        self.noise, self.y = [t[:n] for t in make_pairs(20, 50000, balanced=True)]
        self.adm = Adm()

    def run(self, it):
        ga = self.ga
        spec = ga.arm_spec(it['arm'])
        outs = []
        for i in range(0, self.n, BATCH):
            xb, yb = self.noise[i:i + BATCH].to(DEV), self.y[i:i + BATCH].to(DEV)
            outs.append((ga.run_solver(self.net, xb, yb, spec[0], spec[1], self.cfg, True) if isinstance(spec[0], str) else ga.multistep(self.net, xb, yb, *spec, self.cfg, True)).cpu())
        imgs = self.decode(self.vae, torch.cat(outs))
        return dino_of_uint8(self.dino, imgs), self.adm.fid(imgs)


class Dit:
    def __init__(self, n):
        import gen_arm_dit as gd
        from dist_common import load_dino
        from dit_common import decode, load_model, load_vae, make_pairs
        self.gd, self.decode, self.n = gd, decode, n
        self.dn = gd.DiTEDM(load_model(), 1.5)
        self.vae, self.dino, self.make_pairs = load_vae(), load_dino(), make_pairs
        self.noise, self.y = [t[:n] for t in make_pairs(20, 50000, balanced=True)]
        self.adm = Adm()
        halves = [O / 'banks' / f'dit_ddim250_half{h}.pt' for h in (0, 1)]
        self.bank = torch.cat([torch.load(p) for p in halves]) if all(p.exists() for p in halves) else None

    def solve(self, noise, y, arm):
        return torch.cat([self.gd.solve(self.dn, noise[i:i + BATCH].to(DEV), y[i:i + BATCH].to(DEV), arm).cpu() for i in range(0, len(noise), BATCH)])

    def make_bank_half(self, half):
        noise, y = [t[half * 1000:(half + 1) * 1000] for t in self.make_pairs(2, 2000, balanced=True)]
        feats = dino_of_uint8(self.dino, self.decode(self.vae, self.solve(noise, y, 'ddim250')))
        torch.save(feats, O / 'banks' / f'dit_ddim250_half{half}.pt')

    def run(self, it):
        imgs = self.decode(self.vae, self.solve(self.noise, self.y, it['arm']))
        return dino_of_uint8(self.dino, imgs), self.adm.fid(imgs)


class Edm2:
    def __init__(self, n):
        import edm2_common as ec
        import oc_edm2 as oc
        import solvers_edm2 as se
        self.ec, self.oc, self.se, self.n = ec, oc, se, n
        self.net, self.gnet, self.enc, self.guidance = ec.load_nets(oc.PRESET, DEV)
        self.feat = oc.Featurizer(self.enc, oc.load_dino(DEV))
        self.bank = torch.load(oc.REFS / 'bank.pt')['feats'].float()

    def run(self, it):
        ec = self.ec
        hook = self.se.make_hook(it['method'], it['n'])
        stats, lats = ec.StreamStats(DEV), []
        for i in range(0, self.n, 32):
            lat, _ = ec.sample(hook, self.net, self.gnet, list(range(i, min(i + 32, self.n))), self.guidance, DEV)
            stats.update(ec.decode(self.enc, lat))
            lats.append(lat.float())
        tmp = f'/tmp/ra_edm2_{os.getpid()}.npz'
        stats.save(tmp)
        fid = float(ec.metrics(ec.merge_shards([tmp]))['fid'])
        os.remove(tmp)
        return self.feat(torch.cat(lats)).cpu(), fid


class EdmPixel:
    def __init__(self, model, n):
        if model != 'cifar':
            os.environ['DS'] = DS_NAMES[model]
            import ffq
            self.ec, self.batch = ffq.ec, 250
            refs = f'{R}/edm_ffhq_afhq/refs/{DS_NAMES[model]}'
        else:
            import edm_common as ec
            self.ec, self.batch = ec, 500
            refs = f'{R}/edm_cifar/refs'
        import design_edm as de
        self.de, self.n = de, n
        self.net = self.ec.load_net()
        self.dino = de.load_dino()
        self.bank = de.feats_nograd(self.dino, torch.load(f'{refs}/bank.pt')['ref'].to(DEV)).cpu()

    def run(self, it):
        parts = it['arm'].split(':')
        fn = self.ec.diff_sampler(parts[0], int(parts[1]), len(parts) > 2)
        imgs = self.ec.gen(fn, self.net, list(range(self.n)), self.batch)
        x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().to(DEV) / 127.5 - 1
        return self.de.feats_nograd(self.dino, x).cpu(), float(self.ec.fid(imgs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--part', type=int, default=0)
    p.add_argument('--nparts', type=int, default=1)
    p.add_argument('--n', type=int, default=5000)
    p.add_argument('--bank-dit-half', type=int, default=-1)
    p.add_argument('--limit-items', type=int, default=0)
    p.add_argument('--out', default=str(O / 'results'))
    a = p.parse_args()
    if a.model in ('sit', 'results/experiments/flowdcn'):
        runner = SitLike(a.model, a.n)
    elif a.model == 'dit':
        runner = Dit(a.n)
        if a.bank_dit_half >= 0:
            runner.make_bank_half(a.bank_dit_half)
            return
        assert runner.bank is not None, 'DiT bank halves missing'
    elif a.model == 'edm2':
        runner = Edm2(a.n)
    else:
        runner = EdmPixel(a.model, a.n)
    items = lpt_split(json.load(open(O / 'manifest.json'))[a.model], a.nparts, a.part)
    if a.limit_items:
        items = items[:a.limit_items]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    path = Path(a.out) / f'{a.model}_part{a.part}of{a.nparts}.jsonl'
    done = {json.loads(l)['arm'] + str(json.loads(l)['n']) for l in open(path)} if path.exists() else set()
    for it in items:
        if it['arm'] + str(it['n']) in done:
            continue
        t0 = time.time()
        try:
            feats, fid5k = runner.run(it)
            row = dict(it, model=a.model, n_samples=a.n, mmd2=mmd2_f64(feats, runner.bank), fd=frechet(feats, runner.bank), fid5k=fid5k, bank_n=len(runner.bank), wall_s=time.time() - t0)
        except Exception as e:
            row = dict(it, model=a.model, error=repr(e))
        print(json.dumps(row), flush=True)
        with open(path, 'a') as f:
            f.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
