"""Smoothness table: regularity.py smooth_part protocol (256 final states at the trained MMD N4 control, 16 unit directions, eps 0.01/0.03/0.1) for six feature nets and 3 independent draws; pixel models add gradient-noise SE at the final recipe's DDIM-tableau init."""
import argparse
import json
import os
import sys
import time

R = '.'
MODEL = sys.argv[sys.argv.index('--model') + 1]
DSMAP = dict(cifar10='results/experiments/cifar10', ffhq='ffhq', afhqv2='afhqv2')
if MODEL in DSMAP:
    os.environ['DS'] = MODEL
sys.path.insert(0, f'{R}/consolidated/regularity/scripts')
sys.path.insert(0, f'{R}/consolidated/smoothness_table/scripts')
sys.path.insert(0, f'{R}/final_ours/cifar/scripts')

import numpy as np
import torch
import torch.nn.functional as F

import regularity as rg
import nets

OUT = f'{R}/consolidated/smoothness_table/out'
DEV = rg.DEV
EPS = [0.01, 0.03, 0.1]
PIXEL = ('results/experiments/cifar10', 'ffhq', 'afhqv2')


def make_dec(m):
    """Final state -> decoded image in [0, 1] (pixel models: the state itself)."""
    if m.kind in PIXEL:
        return lambda x: ((x + 1) / 2).clamp(0, 1)
    if m.kind == 'edm2':
        f = m.ctx['feat']
        return lambda x: f.vae.decode((x - f.bias) / f.scale)['sample'].clamp(0, 1)
    return lambda x: ((m.vae.decode(x / 0.18215).sample + 1) / 2).clamp(0, 1)


def stats(v):
    q = torch.quantile(v, torch.tensor([0.25, 0.5, 0.75]))
    return dict(median=float(q[1]), q25=float(q[0]), q75=float(q[2]))


@torch.no_grad()
def smooth_draw(m, dec, phis, draw, ns, ndir, chunk):
    t0 = time.time()
    perm = torch.randperm(len(m.noise), generator=torch.Generator().manual_seed(1000 + draw))[:ns].to(DEV)
    gen = torch.Generator(device=DEV).manual_seed(2000 + draw)
    x = torch.cat([m.roll(perm[i:i + chunk], False) for i in range(0, ns, chunk)])
    sl = [slice(i, i + chunk) for i in range(0, ns, chunk)]
    phi0 = {n: torch.cat([p(dec(x[s])) for s in sl]) for n, p in phis.items()}
    rms = x.flatten(1).pow(2).mean(1).sqrt().view(-1, 1, 1, 1)
    dim = x[0].numel()
    acc = {n: {e: dict(lip_rel=[], nonlin=[]) for e in EPS} for n in phis}
    for k in range(ndir):
        u = torch.randn(x.shape, device=DEV, generator=gen)
        u = u / u.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        for e in EPS:
            d = e * rms * np.sqrt(dim) * u
            fp = {n: [] for n in phis}
            fm = {n: [] for n in phis}
            for s in sl:
                ip, im = dec(x[s] + d[s]), dec(x[s] - d[s])
                for n, p in phis.items():
                    fp[n].append(p(ip))
                    fm[n].append(p(im))
            for n in phis:
                a, b = torch.cat(fp[n]), torch.cat(fm[n])
                acc[n][e]['lip_rel'].append(((a - phi0[n]).norm(dim=1) / e).cpu())
                acc[n][e]['nonlin'].append(((a + b - 2 * phi0[n]).norm(dim=1) / (a - b).norm(dim=1)).cpu())
        print(f'draw {draw} dir {k + 1}/{ndir} {time.time() - t0:.0f}s', flush=True)
    res = dict(model=m.kind, draw=draw, secs=time.time() - t0, x_rms_mean=float(rms.mean()), dim=dim, ns=ns, ndir=ndir, nets={})
    for n in phis:
        res['nets'][n] = {f'{k}_eps{e}': stats(torch.cat(v)) for e in EPS for k, v in acc[n][e].items()}
    return res


class GradShim:
    """regularity.grad_part interface over the final recipe's DDIM tableau (controls: log a_1..a_N as 'w', B as 'C') and one feature net."""

    def __init__(self, m, fp, T, noise, phi, dec, bank):
        self.m, self.T, self.noise, self.phi, self.dec, self.bank = m, T, noise, phi, dec, bank
        self.params, self.names = T.params, ['w', 'C']

    def roll(self, idx, grad):
        return self.T.rollout(self.m.net, self.noise[idx], grad)

    def feat(self, z, grad):
        return self.phi(self.dec(z))


def grad_pixel(m, phis, dec, ng, chunk):
    import final_pixel as fp  # sets up the final recipe's tableau code; read-only
    s, B = fp.ddim_tableau(4)
    T = fp.Tableau(s, B)
    noise = torch.load(f'{fp.REFS}/calib.pt')['noise'].to(DEV)
    ref = torch.load(f'{fp.REFS}/bank.pt')['ref'].to(DEV)
    out = {}
    for n, p in phis.items():
        try:
            with torch.no_grad():
                bank = torch.cat([p(dec(ref[i:i + 100])) for i in range(0, len(ref), 100)])
            sh = GradShim(m, fp, T, noise, p, dec, bank)
            out[n] = rg.grad_part(sh, chunk, ng)
        except Exception as ex:
            out[n] = dict(error=repr(ex))
        print('grad', n, json.dumps(out[n]), flush=True)
        json.dump(dict(model=m.kind, init='final_pixel DDIM tableau N4', ng=ng, nets=out), open(f'{OUT}/{m.kind}_grad.json', 'w'), indent=1)
        torch.cuda.empty_cache()


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--model', required=True)
    pa.add_argument('--draws', type=int, default=3)
    pa.add_argument('--ns', type=int, default=256)
    pa.add_argument('--ndir', type=int, default=16)
    pa.add_argument('--chunk-s', type=int, default=64)
    pa.add_argument('--ng', type=int, default=1000)
    pa.add_argument('--chunk-g', type=int, default=20)
    pa.add_argument('--no-grad-part', action='store_true')
    a = pa.parse_args()
    rg.seed_all(0)
    os.makedirs(OUT, exist_ok=True)
    if a.model == 'edm2':
        for k in [k for k in sys.modules if k.split('.')[0] in ('torch_utils', 'dnnlib')]:
            del sys.modules[k]
        sys.path.insert(0, os.path.abspath(f'{R}/edm2_img512/vendor/edm2'))
    m = rg.Model(a.model, 'mmd', 4)
    dec = make_dec(m)
    with torch.no_grad():
        res_side = dec(m.roll(torch.arange(1, device=DEV), False)).shape[-1]
    phis = nets.build_all(res_side, DEV)
    print('native decoded side', res_side, flush=True)
    for draw in range(a.draws):
        res = smooth_draw(m, dec, phis, draw, a.ns, a.ndir, a.chunk_s)
        json.dump(res, open(f'{OUT}/{a.model}_draw{draw}.json', 'w'), indent=1)
    if a.model in PIXEL and not a.no_grad_part:
        grad_pixel(m, phis, dec, a.ng, a.chunk_g)


if __name__ == '__main__':
    main()
