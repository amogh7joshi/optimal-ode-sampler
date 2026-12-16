"""E4 endpoint shadow price. termcost mmdfix EMA controls (fixed endpoint), EDM2 / SiT, N4/N6, seeds 123-125, on the 1000 held-out test noises of heldout_J; J = recipe-B mmd_patch, fp64 MMD.
nu = dJ/da_N at the fixed endpoint: autograd through the tableau build (constraints included) of the last row x_N(a_N) = a_N z + sum_j B_Nj F_j (/(1 + a_N) for flows), F_j from a no-grad rollout
(a_N enters no network call: tau = a_0..a_{N-1}); closed form sum_i <grad_x J, dx/da_N>, dx/da_N = z - F_{N-1}/a_0 (EDM2) or [(z - F_{N-1}/a_0) - x] / (1 + a_N) (flow).
Predicted dJ = nu (a_N^free - a_N^fix) and nu_log (log a_N^free - log a_N^fix); measured dJ = J(FINAL B ema) - J(mmdfix ema), same batch, fp64. CLI: run --model edm2|sit | report."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

R = Path('.')
E4 = R / 'final_ours' / 'analysis' / 'E4'
NS, SEEDS, BS = (4, 6), (123, 124, 125), 8


class Edm2:
    def __init__(self):
        sys.path.insert(0, str(R / 'edm2_img512' / 'structure' / 'scripts'))
        import structure as st
        self.st = st
        self.ctx = st.oc.load_ctx(st.DEV)
        self.noise, self.labels, _ = st.de.load_split(self.ctx, str(st.oc.REFS), 'test')
        self.bank = st.de.patch_bank(self.ctx, str(st.oc.REFS)).double()
        self.flow = False

    def paths(self, n, s):
        return R / 'final_ours' / 'edm2' / 'termcost' / 'controls' / f'tc_mmdfix_N{n}_s{s}_ema.json', R / 'final_ours' / 'edm2' / 'controls' / f'finB_N{n}_s{s}_ema.json'

    def tableau(self, p):
        return self.st.Tableau(*(np.array(p[k]) for k in ('a', 'B', 'tau')), self.st.CONS['A4no2'], torch.float32)

    def denoise(self, u, s, i0, i1):
        return self.st.oc.guided(self.ctx['net'], self.ctx['gnet'], self.ctx['w'], u, s, self.labels[i0:i1])

    def feats(self, x, grad):
        return self.ctx['feat'](x, grad=grad, patch=True, chunk=2) if grad else self.ctx['feat'](x, patch=True)

    def mmd(self, f):
        return self.st.oc.mmd2(f.double(), self.bank)


class Sit:
    def __init__(self):
        sys.path.insert(0, str(R / 'sit_xl2' / 'final_ours' / 'scripts'))
        import final_flow as ff
        self.ff = ff
        self.net, self.vel = ff.load_net('sit')
        self.vae, self.dino = ff.sc.load_vae(), ff.load_dino()
        self.bank = ff.load_bank('sit', 'B').double()
        test = torch.load(ff.sc.guided_path(f'{ff.sc.ROOT}/refs_test.pt'), weights_only=False)['test']
        self.noise, self.labels = test['noise'].to(ff.DEV), test['y'].to(ff.DEV)
        self.flow = True

    def paths(self, n, s):
        return R / 'final_ours' / 'sit' / 'termcost' / 'controls' / f'Bmmdfix_N{n}_s{s}_ema.json', R / 'final_ours' / 'sit' / 'controls' / f'B_N{n}_s{s}_ema.json'

    def tableau(self, p):
        return self.ff.Tableau(np.array(p['a']), np.array(p['B']))

    def denoise(self, u, s, i0, i1):
        return self.ff.denoise(self.vel, self.net, u, s, self.labels[i0:i1])

    def feats(self, x, grad):
        return self.ff.feats('B', self.vae, self.dino, x, grad)

    def mmd(self, f):
        return self.ff.mmd2(f.double(), self.bank)


def rollout(H, a, B, tau, keep):
    """No-grad tableau rollout on all test noises; returns x_N and (if keep) the per-stage F_j."""
    xs, Fs = [], [[] for _ in range(len(tau))]
    with torch.no_grad():
        for i in range(0, len(H.noise), 125):
            z, F = H.noise[i:i + 125], []
            for k in range(len(tau)):
                u = a[k] * z
                for j in range(k):
                    u = u + B[k, j] * F[j]
                F.append(H.denoise(u, tau[k], i, i + len(z)))
            y = a[-1] * z + sum(B[-1, j] * F[j] for j in range(len(tau)))
            xs.append(y / (1 + a[-1]) if H.flow else y)
            if keep:
                for j in range(len(tau)):
                    Fs[j].append(F[j])
    return torch.cat(xs), ([torch.cat(f) for f in Fs] if keep else None)


def J_of(H, x):
    with torch.no_grad():
        f = torch.cat([H.feats(x[i:i + 64], False) for i in range(0, len(x), 64)])
    return f


def run(model):
    H = Edm2() if model == 'edm2' else Sit()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = {}
    for n in NS:
        for s in SEEDS:
            pfix, pfree = (json.load(open(p)) for p in H.paths(n, s))
            T = H.tableau(pfix)
            a, B, tau = (v.detach() for v in T.build())
            x, F = rollout(H, a, B, tau, keep=True)
            f = J_of(H, x).double().requires_grad_(True)
            J = H.mmd(f)
            gf = torch.autograd.grad(J, f)[0]
            sc = 1.0 / max(float(gf.pow(2).mean().sqrt()), 1e-300)
            G = torch.zeros_like(x)
            for i in range(0, len(x), BS):
                xc = x[i:i + BS].detach().requires_grad_(True)
                H.feats(xc, True).backward((gf[i:i + BS] * sc).float())
                G[i:i + BS] = xc.grad
            z = H.noise
            a2, B2, _ = T.build()
            xl = a2[-1] * z + sum(B2[-1, j] * F[j] for j in range(len(F)))
            if H.flow:
                xl = xl / (1 + a2[-1])
            g_la = torch.autograd.grad((xl.double() * G.double()).sum() / sc, T.la)[0]
            aN = float(a[-1])
            nu_log_auto = float(g_la[-1])
            nu_auto = nu_log_auto / aN
            d = z - F[-1] / a[0]
            if H.flow:
                d = (d - x) / (1 + a[-1])
            nu_cf = float((d.double() * G.double()).sum()) / sc
            pfa = np.array(pfree['a'])
            Tf = H.tableau(pfree)
            af, Bf, tf = (v.detach() for v in Tf.build())
            xf, _ = rollout(H, af, Bf, tf, keep=False)
            with torch.no_grad():
                Jf = float(H.mmd(J_of(H, xf)))
            aNf = float(pfa[-1])
            r = dict(model=model, n=n, seed=s, aN_fixed=aN, aN_free=aNf, J_fixed=float(J), J_free=Jf, nu_dJ_daN_autograd=nu_auto, nu_dJ_dlogaN_autograd=nu_log_auto, nu_dJ_daN_closedform=nu_cf,
                     rel_diff_cf_vs_auto=abs(nu_cf - nu_auto) / max(abs(nu_auto), 1e-300), pred_dJ_linear_aN=nu_auto * (aNf - aN), pred_dJ_linear_logaN=nu_log_auto * (np.log(aNf) - np.log(aN)), meas_dJ=Jf - float(J), n_test=len(z))
            out[f'{model}_N{n}_s{s}'] = r
            print(json.dumps(r), flush=True)
            json.dump(out, open(E4 / f'{model}.json', 'w'), indent=1)


def fids(model, n, s):
    if model == 'edm2':
        rows = {}
        for p in (R / 'final_ours' / 'edm2' / 'termcost' / 'results.jsonl', R / 'final_ours' / 'edm2' / 'results.jsonl'):
            for line in open(p):
                q = json.loads(line)
                rows[q['method']] = q.get('fid')
        return rows.get(f'ours_tc_mmdfix_N{n}_s{s}_ema_50k'), rows.get(f'ours_finB_N{n}_s{s}_ema_50k')
    tc, fin = (json.load(open(p)) for p in (R / 'final_ours' / 'sit' / 'termcost' / 'results.json', R / 'final_ours' / 'sit' / 'results_50k.json'))
    return (tc.get(f'Bmmdfix_N{n}_s{s}_ema') or {}).get('fid'), (fin.get(f'B_N{n}_s{s}_ema') or {}).get('fid')


def report():
    L = ['# E4 endpoint shadow price (termcost mmdfix EMA controls, held-out batch of heldout_J: 1000 test noises, J = mmd_patch fp64)', '',
         'nu = dJ/da_N (a_N = sigma_N for EDM2; a_N for SiT, x = y/(1+a_N)); nu_log = dJ/dlog a_N (the trained coordinate). Closed form = sum_i <grad_x J, dx/da_N> from the last tableau row only. pred = first-order dJ to the FINAL B learned endpoint; meas = J(FINAL B ema) - J(mmdfix ema), same batch.', '',
         '| model | N | seed | a_N fixed | a_N free | nu = dJ/da_N (autograd) | nu closed form | rel diff | nu_log = dJ/dlog a_N | pred dJ (linear in a_N) | pred dJ (linear in log a_N) | meas dJ | J fixed | J free | FID-50k fixed | FID-50k free |', '|' + '---|' * 16]
    for model in ('edm2', 'sit'):
        p = E4 / f'{model}.json'
        if not p.exists():
            continue
        for r in json.load(open(p)).values():
            ffx, ffr = fids(model, r['n'], r['seed'])
            g = lambda v: '-' if v is None else f'{v:.3f}'
            L.append(f"| {model} | {r['n']} | {r['seed']} | {r['aN_fixed']:.4g} | {r['aN_free']:.4g} | {r['nu_dJ_daN_autograd']:.4e} | {r['nu_dJ_daN_closedform']:.4e} | {r['rel_diff_cf_vs_auto']:.2e} | {r['nu_dJ_dlogaN_autograd']:.4e} | "
                     f"{r['pred_dJ_linear_aN']:.4e} | {r['pred_dJ_linear_logaN']:.4e} | {r['meas_dJ']:.4e} | {r['J_fixed']:.4e} | {r['J_free']:.4e} | {g(ffx)} | {g(ffr)} |")
    (E4 / 'README.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['run', 'report'])
    pa.add_argument('--model', choices=['edm2', 'sit'])
    a = pa.parse_args()
    run(a.model) if a.cmd == 'run' else report()
