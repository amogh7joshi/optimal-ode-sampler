"""E1 ensemble stationarity. Per-sample control-gradient contributions g_i = (dx_N^i/dU)^T grad_{x_N^i} K, K = recipe-B objective (fp64 MMD) on the 256 held-out noises.
CLI: run --model edm2|sit --n N --seed S | aggregate."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

R = '.'
OC = Path(R).resolve()
E1 = OC / 'final_ours' / 'analysis' / 'E1'
NT, BS = 256, 8
DEV = 'cuda'
BLOCKS = ('grid', 'endpoint', 'B', 'all')


class Edm2:
    def __init__(self):
        sys.path.insert(0, str(OC / 'edm2_img512' / 'structure' / 'scripts'))
        import structure as st
        self.st = st
        self.ctx = st.oc.load_ctx(DEV)
        for m in (self.ctx['net'], self.ctx['gnet']):
            m.use_fp16 = False
        self.noise, self.labels, _ = (v[:NT] for v in st.de.load_split(self.ctx, str(st.oc.REFS), 'test'))
        self.bank = st.de.patch_bank(self.ctx, str(st.oc.REFS))
        self.ctl = OC / 'final_ours' / 'edm2' / 'controls'
        self.prefix = 'finB'

    def tableau(self, n, name):
        if name == 'init':
            return self.st.Tableau(*self.st.ddim_tableau(n), self.st.CONS['A4no2'], torch.float32)
        p = json.load(open(self.ctl / f'{self.prefix}_N{n}_s{self.seed}{name}.json'))
        return self.st.Tableau(*(np.array(p[k]) for k in ('a', 'B', 'tau')), self.st.CONS['A4no2'], torch.float32)

    def params(self, T):
        return [T.la, T.Bf]

    def roll(self, T, i0, i1):
        a, B, tau = T.build()
        return self.st.tab_rollout(self.ctx['net'], self.ctx['gnet'], self.ctx['w'], self.noise[i0:i1], self.labels[i0:i1], a, B, tau)

    def feats(self, z, grad):
        return self.ctx['feat'](z, grad=grad, patch=True, chunk=2) if grad else self.ctx['feat'](z, patch=True)

    def mmd(self, f):
        return self.st.oc.mmd2(f.double(), self.bank.double())


class Sit:
    def __init__(self):
        sys.path.insert(0, str(OC / 'sit_xl2' / 'final_ours' / 'scripts'))
        import final_flow as ff
        self.ff = ff
        self.net, self.vel = ff.load_net('sit')
        self.vae, self.dino = ff.sc.load_vae(), ff.load_dino()
        self.bank = ff.load_bank('sit', 'B')
        test = torch.load(ff.sc.guided_path(f'{ff.sc.ROOT}/refs_test.pt'), weights_only=False)['test']
        self.noise, self.labels = test['noise'][:NT].to(DEV), test['y'][:NT].to(DEV)
        self.ctl = ff.OUT['sit'] / 'controls'
        self.prefix = 'B'

    def tableau(self, n, name):
        if name == 'init':
            return self.ff.Tableau(*self.ff.euler_tableau(n))
        p = json.load(open(self.ctl / f'{self.prefix}_N{n}_s{self.seed}{name}.json'))
        return self.ff.Tableau(np.array(p['a']), np.array(p['B']))

    def params(self, T):
        return [T.la, T.Bf]

    def roll(self, T, i0, i1):
        a, B, tau = T.build()
        return self.ff.tab_rollout(self.vel, self.net, self.noise[i0:i1], self.labels[i0:i1], a, B, tau)

    def feats(self, z, grad):
        return self.ff.feats('B', self.vae, self.dino, z, grad)

    def mmd(self, f):
        return self.ff.mmd2(f.double(), self.bank.double())


def split_blocks(g, n, bmask):
    """g: [S, N + nB] in order (log a_1..a_N, free B entries)."""
    return dict(grid=g[:, :n - 1], endpoint=g[:, n - 1:n], B=g[:, n:], all=g)


def stats(g):
    tot = g.sum(0)
    out = dict(norm_sum=float(tot.norm()), sum_norms=float(g.norm(dim=1).sum()))
    out['ratio'] = out['norm_sum'] / max(out['sum_norms'], 1e-300)
    u = g / g.norm(dim=1, keepdim=True).clamp_min(1e-300)
    c = u @ u.T
    iu = torch.triu_indices(len(g), len(g), 1)
    out['median_pairwise_cos'] = float(c[iu[0], iu[1]].median())
    out['mean_g_component'] = tot.tolist()
    return out


def run(model, n, seed):
    H = Edm2() if model == 'edm2' else Sit()
    H.seed = seed
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    res, gs = {}, {}
    for name in ('init', '_ema', '_final', ''):
        label = 'init' if name == 'init' else (name[1:] or 'best_val')
        T = H.tableau(n, name)
        mask = T.bmask.bool()
        with torch.no_grad():
            xN = torch.cat([H.roll(T, i, min(i + 32, NT)) for i in range(0, NT, 32)])
            f = torch.cat([H.feats(xN[i:i + 32], False) for i in range(0, NT, 32)])
        f = f.double().requires_grad_(True)
        K = H.mmd(f)
        gf = torch.autograd.grad(K, f)[0]
        sc = 1.0 / max(float(gf.pow(2).mean().sqrt()), 1e-300)
        G = torch.zeros_like(xN)
        for i in range(0, NT, BS):
            zc = xN[i:i + BS].detach().requires_grad_(True)
            H.feats(zc, True).backward((gf[i:i + BS] * sc).float())
            G[i:i + BS] = zc.grad
        rows = []
        for i in range(NT):
            x = H.roll(T, i, i + 1)
            ga, gB = torch.autograd.grad(x, [T.la, T.Bf], grad_outputs=G[i:i + 1])
            rows.append(torch.cat([ga.double(), gB[mask].double()]) / sc)
        g = torch.stack(rows)
        blocks = split_blocks(g, n, mask)
        r = dict(K=float(K), n_free=int(g.shape[1]), a=T.build(dtype=torch.float64)[0].tolist(), **{b: stats(blocks[b]) for b in BLOCKS})
        res[label] = r
        gs[label] = g.cpu().numpy()
        print(model, n, seed, label, 'K', r['K'], 'all', {k: r['all'][k] for k in ('norm_sum', 'sum_norms', 'ratio', 'median_pairwise_cos')}, flush=True)
    tag = f'{model}_N{n}_s{seed}'
    json.dump(res, open(E1 / 'results' / f'{tag}.json', 'w'), indent=1)
    np.savez(E1 / 'results' / f'{tag}_g.npz', **gs)


def aggregate():
    L = ['# E1 ensemble stationarity (per-sample gradient contributions, 256 held-out noises, K = recipe-B objective, fp64 MMD)', '',
         'Columns: ratio = ||sum g|| / sum ||g||; cos = median pairwise cosine. Blocks: grid = log a_1..a_{N-1}, endpoint = log a_N, B = free B entries. Per-seed values in results/<model>_N<n>_s<seed>.json; per-sample g in results/*_g.npz (keys init, ema, final, best_val).', '']
    for f in sorted((E1 / 'results').glob('*_s*.json')):
        d = json.load(open(f))
        L += [f'## {f.stem}', '', '| control | block | ||sum g|| | sum ||g|| | ratio | cos | K |', '|---|---|---|---|---|---|---|']
        for lab, r in d.items():
            for b in BLOCKS:
                s = r[b]
                L.append(f"| {lab} | {b} | {s['norm_sum']:.3e} | {s['sum_norms']:.3e} | {s['ratio']:.4f} | {s['median_pairwise_cos']:.4f} | {r['K']:.3e} |")
        L.append('')
    (E1 / 'README.md').write_text('\n'.join(L))


if __name__ == '__main__':
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['run', 'aggregate'])
    pa.add_argument('--model', choices=['edm2', 'sit'])
    pa.add_argument('--n', type=int)
    pa.add_argument('--seed', type=int)
    a = pa.parse_args()
    run(a.model, a.n, a.seed) if a.cmd == 'run' else aggregate()
