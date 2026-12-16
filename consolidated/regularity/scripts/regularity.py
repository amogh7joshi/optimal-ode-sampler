"""Section C: gradient noise of the MMD objective w.r.t. controls and smoothness of phi = DINO(decode(x_N)); one (model, control) per call."""
import argparse
import json
import os
import sys
import time

R = '.'
MODEL = sys.argv[sys.argv.index('--model') + 1]
if MODEL in ('ffhq', 'afhqv2'):
    os.environ['DS'] = MODEL
if MODEL in ('sit', 'results/experiments/flowdcn'):
    os.environ['SIT_GUIDANCE'] = 'g1375c4'
for p in ('results/experiments/sit_xl2/scripts', 'results/experiments/sit_xl2/distribution/scripts', 'results/experiments/sit_xl2/controlled/scripts', 'results/experiments/flowdcn/scripts', 'results/experiments/edm2_img512/scripts', 'results/experiments/edm_cifar/scripts', 'results/experiments/edm_ffhq_afhq/scripts'):
    sys.path.insert(0, f'{R}/{p}')

import numpy as np
import torch
import torch.utils.checkpoint

OUT = f'{R}/consolidated/regularity/out'
DEV = 'cuda'


def seed_all(s):
    torch.manual_seed(s)
    np.random.seed(s)


def mmd2(a, b):
    """Unbiased cubic-kernel MMD^2 in float64."""
    a, b = a.double(), b.double()
    d = a.shape[1]
    kaa, kbb, kab = (a @ a.T / d + 1) ** 3, (b @ b.T / d + 1) ** 3, (a @ b.T / d + 1) ** 3
    n, m = len(a), len(b)
    return (kaa.sum() - kaa.diagonal().sum()) / (n * (n - 1)) + (kbb.sum() - kbb.diagonal().sum()) / (m * (m - 1)) - 2 * kab.mean()


class Model:
    """Uniform interface: self.params (leaf tensors), roll(idx, grad) -> final states, feat(z, grad) -> features, bank, n."""

    def __init__(self, kind, ctl, n=4):
        self.kind, self.n = kind, n
        getattr(self, f'setup_{kind}')(ctl)
        self.names = ['w', 'C'] + (['xi'] if self.xi is not None else [])
        self.params = [self.w, self.Cf] + ([self.xi] if self.xi is not None else [])
        for p in self.params:
            p.requires_grad_(True)

    def leaf(self, a):
        return torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV)

    def setup_sit(self, ctl):
        import sit_common as sc
        import dist_common as dc
        import design
        self.sc, self.dc, self.design = sc, dc, design
        self.net, self.vae, self.dino = sc.load_model(), sc.load_vae(), dc.load_dino()
        cal = torch.load(f'{R}/sit_xl2/controlled/refs_calib_g1375c4.pt')['calib']
        self.noise, self.y = cal['noise'].to(DEV), cal['y'].to(DEV)
        self.bank = dc.bank_feats(self.dino)
        self.M = design.mask('ours3', self.n)
        self.xi = None
        if ctl == 'classical':
            w0, C0 = np.full(self.n, np.log(1.0 / self.n)), np.zeros((self.n, self.n))
        else:
            p = json.load(open(f'{R}/sit_xl2/controlled/controls/g1375c4_mmd_N{self.n}.json'))
            w0, C0 = np.log(p['dt']), np.array(p['C'])
        self.w, self.Cf = self.leaf(w0), self.leaf(C0)

    def setup_flowdcn(self, ctl):
        import design_fdcn as df
        import flowdcn_common as fc
        import sit_common as sc
        import dist_common as dc
        self.df, self.fc, self.dc = df, fc, dc
        self.net, self.vae, self.dino = fc.load_model(), sc.load_vae(), dc.load_dino()
        cal = torch.load(f'{R}/flowdcn/controlled/refs_calib.pt')['calib']
        self.noise, self.y = cal['noise'].to(DEV), cal['y'].to(DEV)
        self.bank = df.load_bank()
        self.M = df.mask('ours3', self.n)
        if ctl == 'classical':
            w0, C0, xi0 = np.full(self.n, np.log(1.0 / self.n)), np.zeros((self.n, self.n)), None
        else:
            p = json.load(open(f'{R}/flowdcn/controlled/controls/fdcn_mmd_N{self.n}.json'))
            w0, C0, xi0 = np.log(p['dt']), np.array(p['C']), (np.array(p['xi']) if p['xi_on'] else None)
        self.w, self.Cf = self.leaf(w0), self.leaf(C0)
        self.xi = None if xi0 is None else self.leaf(xi0)

    def setup_edm2(self, ctl):
        import oc_edm2 as oc
        self.oc = oc
        self.ctx = oc.load_ctx()
        d = torch.load(f'{R}/edm2_img512/refs_ours/calib.pt')
        self.noise, self.labels = oc.seed_inputs(self.ctx['net'], d['seeds'])
        self.bank = torch.load(f'{R}/edm2_img512/refs_ours/bank.pt')['feats'].to(DEV)
        self.M = oc.mask(self.n)
        w0, C0, xi0 = oc.init_params('ddim' if ctl == 'classical' else f'ctl:mmd_N{self.n}', self.n)
        self.w, self.Cf = self.leaf(w0), self.leaf(C0)
        self.xi = None if (ctl == 'classical' or not np.any(xi0)) else self.leaf(xi0)

    def setup_pixel(self, ctl):
        if self.kind in ('ffhq', 'afhqv2'):
            import ffq  # noqa: F401
        import edm_common as ec
        import oc_edm
        import design_edm as de
        self.ec, self.oc, self.de = ec, oc_edm, de
        self.net, self.dino = ec.load_net(), de.load_dino()
        for p in self.net.parameters():
            p.requires_grad_(False)
        refs = oc_edm.REFS
        self.noise = torch.load(f'{refs}/calib.pt')['noise'].to(DEV)
        self.bank = de.feats_nograd(self.dino, torch.load(f'{refs}/bank.pt')['ref'].to(DEV))
        self.M = oc_edm.mask('ours3', self.n)
        w0, C0 = oc_edm.init_params('ddim' if ctl == 'classical' else 'ctl:ddim_mmd_N%d' % self.n, self.n)
        self.w, self.Cf = self.leaf(w0), self.leaf(C0)
        self.xi = None

    setup_cifar10 = setup_ffhq = setup_afhqv2 = setup_pixel

    def roll(self, idx, grad, w=None, Cf=None, xi=None):
        w = self.w if w is None else w
        Cf = self.Cf if Cf is None else Cf
        xi = self.xi if xi is None else xi
        C = Cf * self.M
        if self.kind == 'sit':
            return self.design.rollout(self.net, self.noise[idx], self.y[idx], w, C, grad)
        if self.kind == 'results/experiments/flowdcn':
            xi_t = xi if xi is not None else torch.zeros(self.n, device=DEV)
            return self.df.rollout(self.net, self.noise[idx], self.y[idx], w, C, xi_t, grad)
        if self.kind == 'edm2':
            return self.oc.rollout(self.ctx['net'], self.ctx['gnet'], self.ctx['w'], self.noise[idx], self.labels[idx], self.oc.sigmas_from_w(w), C, xi, grad=grad)
        return self.oc.rollout(self.net, self.noise[idx], self.oc.sigmas_from_w(w), C, grad=grad, xi=xi)

    def feat(self, z, grad):
        if self.kind in ('sit', 'results/experiments/flowdcn'):
            return self.dc.feats_grad(self.vae, self.dino, z) if grad else self.dc.feats_nograd(self.vae, self.dino, z)
        if self.kind == 'edm2':
            return self.ctx['feat'](z, grad=grad, chunk=len(z)) if grad else self.ctx['feat'](z)
        return torch.utils.checkpoint.checkpoint(self.de.dino_feats, self.dino, z, use_reentrant=False) if grad else self.de.feats_nograd(self.dino, z)


def flat(acc, names, which):
    """Concatenate the accumulated gradients of the named parameter groups in float64."""
    return torch.cat([a.flatten() for n_, a in zip(names[0], acc) if which is None or n_ in which]).double()


def grad_part(m, chunk, ng):
    """Per-chunk vjp of feature cotangents of MMD(full) and MMD(half) into the controls."""
    t0 = time.time()
    with torch.no_grad():
        f_all = torch.cat([m.feat(m.roll(torch.arange(i, min(i + chunk, ng), device=DEV), False), False) for i in range(0, ng, chunk)])
    h = ng // 2
    cots = {}
    for key, sl in (('full', slice(0, ng)), ('h1', slice(0, h)), ('h2', slice(h, ng))):
        f = f_all[sl].clone().requires_grad_(True)
        g, = torch.autograd.grad(mmd2(f, m.bank), f)
        full = torch.zeros_like(f_all)
        full[sl] = g.float()
        cots[key] = full
    mmd_vals = {k: float(mmd2(f_all[sl], m.bank)) for k, sl in (('full', slice(0, ng)), ('h1', slice(0, h)), ('h2', slice(h, ng)))}
    print(f'forward {time.time() - t0:.0f}s mmd {mmd_vals}', flush=True)
    acc = {k: [torch.zeros_like(p) for p in m.params] for k in cots}
    for i in range(0, ng, chunk):
        idx = torch.arange(i, min(i + chunk, ng), device=DEV)
        for k in (['full', 'h1'] if i < h else ['full', 'h2']):
            f = m.feat(m.roll(idx, True), True)
            gs = torch.autograd.grad(f, m.params, grad_outputs=cots[k][idx].to(f.dtype), allow_unused=True)
            for a_, g in zip(acc[k], gs):
                if g is not None:
                    a_ += g.detach()
        if (i // chunk) % 10 == 0:
            print(f'grad chunk {i}/{ng} {time.time() - t0:.0f}s', flush=True)
    res = dict(mmd=mmd_vals, secs=time.time() - t0)
    for tag, names in (('all', None), ('w', ['w']), ('C', ['C'])):
        g1, g2, gf = (flat(acc[k], (m.names,), names) for k in ('h1', 'h2', 'full'))
        res[f'se_{tag}'] = float((g1 - g2).norm() / 2 / gf.norm())
        res[f'cos_{tag}'] = float(torch.dot(g1, g2) / (g1.norm() * g2.norm()))
        res[f'gnorm_{tag}'] = float(gf.norm())
    return res


def smooth_part(m, ns, ndir, epss, chunk):
    """Lipschitz and nonlinearity ratios of phi at ns final states; random Gaussian directions u, perturbation eps * rms(x_N) * u/||u|| * sqrt(D) has per-element rms eps * rms(x_N)."""
    t0 = time.time()
    gen = torch.Generator(device=DEV).manual_seed(0)
    with torch.no_grad():
        x = torch.cat([m.roll(torch.arange(i, min(i + chunk, ns), device=DEV), False) for i in range(0, ns, chunk)])
        phi0 = torch.cat([m.feat(x[i:i + chunk], False) for i in range(0, ns, chunk)])
        rms = x.flatten(1).pow(2).mean(1).sqrt().view(-1, 1, 1, 1)
        out = {e: dict(lip_abs=[], lip_rel=[], nonlin=[]) for e in epss}
        dim = x[0].numel()
        for _ in range(ndir):
            u = torch.randn(x.shape, device=DEV, generator=gen)
            u = u / u.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
            for e in epss:
                d = e * rms * np.sqrt(dim) * u
                fp = torch.cat([m.feat(x[i:i + chunk] + d[i:i + chunk], False) for i in range(0, ns, chunk)])
                fm = torch.cat([m.feat(x[i:i + chunk] - d[i:i + chunk], False) for i in range(0, ns, chunk)])
                dn = d.flatten(1).norm(dim=1)
                out[e]['lip_abs'].append(((fp - phi0).norm(dim=1) / dn).cpu())
                out[e]['lip_rel'].append(((fp - phi0).norm(dim=1) / e).cpu())
                out[e]['nonlin'].append(((fp + fm - 2 * phi0).norm(dim=1) / (fp - fm).norm(dim=1)).cpu())
            print(f'smooth dir {len(out[epss[0]]["nonlin"])}/{ndir} {time.time() - t0:.0f}s', flush=True)
    res = dict(secs=time.time() - t0, x_rms_mean=float(rms.mean()), dim=dim)
    for e in epss:
        for k, v in out[e].items():
            v = torch.cat(v)
            q = torch.quantile(v, torch.tensor([0.25, 0.5, 0.75]))
            res[f'{k}_eps{e}'] = dict(median=float(q[1]), q25=float(q[0]), q75=float(q[2]))
    return res


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--model', required=True)
    pa.add_argument('--ctl', required=True, choices=['classical', 'mmd'])
    pa.add_argument('--parts', default='grad,smooth')
    pa.add_argument('--n', type=int, default=4)
    pa.add_argument('--ng', type=int, default=1000)
    pa.add_argument('--chunk', type=int, default=20)
    pa.add_argument('--ns', type=int, default=256)
    pa.add_argument('--ndir', type=int, default=16)
    pa.add_argument('--chunk-s', type=int, default=64)
    a = pa.parse_args()
    seed_all(0)
    m = Model(a.model, a.ctl, a.n)
    res = dict(model=a.model, ctl=a.ctl, n=a.n, params=m.names)
    os.makedirs(OUT, exist_ok=True)
    for part in a.parts.split(','):
        res[part] = grad_part(m, a.chunk, a.ng) if part == 'grad' else smooth_part(m, a.ns, a.ndir, [0.01, 0.03, 0.1], a.chunk_s)
        json.dump(res, open(f'{OUT}/{a.model}_{a.ctl}_{a.parts.replace(",", "+")}.json', 'w'), indent=1)
        print(json.dumps(res[part]), flush=True)


if __name__ == '__main__':
    main()
