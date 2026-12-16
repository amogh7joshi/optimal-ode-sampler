"""E11 MSE vs MMD costate / control-gradient alignment, EDM2-S guid-fid N4, evaluation only.
Controls (EMA): mmd_free = FINAL B finB_N4_s<seed>_ema (original), mmd_fixed = tc_mmdfix, mse_free = tc_msefree, mse_fixed = tc_msefix. Noises: first 256 of refs_ours test (seeds 3000000-3000255) with their teacher latents x_ref
(EDM2 Heun 64 steps / 127 NFE, the same teacher as the MSE training target calib.pt 'ref'). K_mse = mean((x_N - x_ref)^2) (training loss up to its constant normaliser); K_mmd = mmd_patch, fp64.
U = A4no2 coordinates (log a_1..a_N, free B entries); for fixed-endpoint arms the free set excludes log a_N (reported both ways). Per-sample machinery as E1 (nets fp32, TF32 off). CLI: run --seed S | report."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

R = Path('.')
E11 = R / 'final_ours' / 'analysis' / 'E11'
sys.path.insert(0, str(R / 'final_ours' / 'analysis' / 'E1' / 'scripts'))
import e1  # noqa: E402

N, NT, BS = 4, 256, 8
CTL = R / 'final_ours' / 'edm2' / 'controls'
TC = R / 'final_ours' / 'edm2' / 'termcost' / 'controls'
ARMS = dict(mmd_free=(CTL, 'finB_N4_s{s}_ema', True), mmd_fixed=(TC, 'tc_mmdfix_N4_s{s}_ema', False), mse_free=(TC, 'tc_msefree_N4_s{s}_ema', True), mse_fixed=(TC, 'tc_msefix_N4_s{s}_ema', False))


def cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-300))


def pstats(c):
    c = np.asarray(c)
    return dict(median=float(np.median(c)), iqr=[float(np.percentile(c, 25)), float(np.percentile(c, 75))], frac_negative=float((c < 0).mean()))


class H(e1.Edm2):
    def __init__(self):
        super().__init__()
        self.ref = self.st.de.load_split(self.ctx, str(self.st.oc.REFS), 'test')[2][:NT].float()

    def tab(self, path, vals=None):
        p = json.load(open(path))
        T = self.st.Tableau(*(np.array(p[k]) for k in ('a', 'B', 'tau')), self.st.CONS['A4no2'], torch.float32)
        if vals is not None:
            with torch.no_grad():
                T.la.copy_(vals[0])
                T.Bf.copy_(vals[1])
        return T

    def costs(self, T):
        with torch.no_grad():
            x = torch.cat([self.roll(T, i, min(i + 32, NT)) for i in range(0, NT, 32)])
            f = torch.cat([self.feats(x[i:i + 32], False) for i in range(0, NT, 32)])
        return x, float((x.double() - self.ref.double()).pow(2).mean()), f


def flat(T, ga, gB):
    return torch.cat([ga.double(), gB[T.bmask.bool()].double()])


def run(seed):
    h = H()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = {}
    for arm, (d, nm, free_end) in ARMS.items():
        path = d / f'{nm.format(s=seed)}.json'
        T = h.tab(path)
        x, kmse, f = h.costs(T)
        f = f.double().requires_grad_(True)
        kmmd = h.mmd(f)
        gf = torch.autograd.grad(kmmd, f)[0]
        sc = 1.0 / max(float(gf.pow(2).mean().sqrt()), 1e-300)
        Pm = torch.zeros_like(x)
        for i in range(0, NT, BS):
            xc = x[i:i + BS].detach().requires_grad_(True)
            h.feats(xc, True).backward((gf[i:i + BS] * sc).float())
            Pm[i:i + BS] = xc.grad
        Pm = Pm.double() / sc
        Ps = 2.0 * (x.double() - h.ref.double()) / x.numel()
        cst = [cos(Ps[i], Pm[i]) for i in range(NT)]
        gs_rows, gm_rows = [], []
        ss, sm = float(Ps.pow(2).mean().sqrt()), float(Pm.pow(2).mean().sqrt())
        for i in range(NT):
            xi = h.roll(T, i, i + 1)
            a1, b1 = torch.autograd.grad(xi, [T.la, T.Bf], grad_outputs=(Ps[i:i + 1] / ss).float(), retain_graph=True)
            a2, b2 = torch.autograd.grad(xi, [T.la, T.Bf], grad_outputs=(Pm[i:i + 1] / sm).float())
            gs_rows.append(flat(T, a1, b1) * ss)
            gm_rows.append(flat(T, a2, b2) * sm)
        Gs, Gm = torch.stack(gs_rows), torch.stack(gm_rows)
        gs, gm = Gs.sum(0), Gm.sum(0)
        nla = T.la.numel()
        keep = torch.ones(len(gs), dtype=torch.bool, device=gs.device)
        if not free_end:
            keep[nla - 1] = False
        r = dict(arm=arm, control=str(path), seed=seed, n=NT, K_mse=kmse, K_mmd=float(kmmd), n_params_all=int(len(gs)), n_params_free=int(keep.sum()), free_includes_aN=free_end,
                 state_space=dict(per_sample_cos=pstats(cst), stacked_cos=cos(Ps.flatten(), Pm.flatten())))
        for lab, k in (('free', keep), ('all_incl_aN', torch.ones_like(keep))):
            a, b = gs[k], gm[k]
            pc = [cos(Gs[i][k], Gm[i][k]) for i in range(NT)]
            unorm = float(torch.cat([T.la.detach().double(), T.Bf.detach()[T.bmask.bool()].double()])[k.to(T.la.device)].norm())
            R_mse, R_mmd = float(a.norm() / Gs[:, k].norm(dim=1).sum()), float(b.norm() / Gm[:, k].norm(dim=1).sum())
            scale_mse, scale_mmd = float(a.norm()) * unorm / kmse, float(b.norm()) * unorm / float(kmmd)
            r[f'control_space_{lab}'] = dict(cos=cos(a, b), inner_sign=int(np.sign(float((a * b).sum()))), per_sample_cos=pstats(pc), norm_g_mse=float(a.norm()), norm_g_mmd=float(b.norm()),
                                             rel_g_mse_over_g_mmd=float(a.norm() / b.norm()), rel_scaled=dict(g_mse_over_Kmse=float(a.norm()) / kmse, g_mmd_over_Kmmd=float(b.norm()) / float(kmmd)),
                                             R_mse=R_mse, R_mmd=R_mmd, norm_U=unorm, g_mse_times_normU_over_K=scale_mse, g_mmd_times_normU_over_K=scale_mmd,
                                             near_zero_mse=bool(R_mse < 0.0625 or scale_mse < 1e-2), near_zero_mmd=bool(R_mmd < 0.0625 or scale_mmd < 1e-2))
        k = keep
        base = [T.la.detach().clone(), T.Bf.detach().clone()]
        steps = {}
        for name, g, own in (('along_g_mmd', gm, float(kmmd)), ('along_g_mse', gs, kmse)):
            gk = torch.zeros_like(g)
            gk[k] = g[k]
            eps = 0.01 * own / float(gk.norm())
            dvec = (gk / gk.norm()).float()
            la = base[0] - eps * dvec[:nla].to(base[0].device)
            Bf = base[1].clone()
            Bf[T.bmask.bool()] = base[1][T.bmask.bool()] - eps * dvec[nla:].to(base[1].device)
            _, km2, f2 = h.costs(h.tab(path, (la, Bf)))
            kd2 = float(h.mmd(f2))
            steps[name] = dict(eps=eps, dK_mse=km2 - kmse, dK_mmd=kd2 - float(kmmd), rel_dK_mse=(km2 - kmse) / kmse, rel_dK_mmd=(kd2 - float(kmmd)) / float(kmmd),
                               first_order_dK_mse=-eps * float((gs[k] * (gk[k] / gk.norm())).sum()), first_order_dK_mmd=-eps * float((gm[k] * (gk[k] / gk.norm())).sum()))
        r['directional'] = steps
        np.savez(E11 / f'pergrad_s{seed}_{arm}.npz', G_mse=Gs.cpu().numpy(), G_mmd=Gm.cpu().numpy(), free_mask=keep.cpu().numpy(), P_mse_norm=Ps.flatten(1).norm(dim=1).cpu().numpy(), P_mmd_norm=Pm.flatten(1).norm(dim=1).cpu().numpy(), state_cos=np.array(cst))
        out[arm] = r
        print(json.dumps(r), flush=True)
        json.dump(out, open(E11 / f'seed{seed}.json', 'w'), indent=1)


def row(r, sp):
    st, c, dr = r['state_space'], r[sp], r['directional']
    nz = lambda flag: ' (NEAR-ZERO)' if flag else ''
    return (f"| {r['seed']} | {r['arm']} | {r['K_mse']:.4e} | {r['K_mmd']:.4e} | {st['per_sample_cos']['median']:.4f} [{st['per_sample_cos']['iqr'][0]:.3f}, {st['per_sample_cos']['iqr'][1]:.3f}] | {st['per_sample_cos']['frac_negative']:.3f} | {st['stacked_cos']:.4f} | "
            f"{c['cos']:.4f} | {c['inner_sign']:+d} | {c['per_sample_cos']['median']:.4f} / {c['per_sample_cos']['frac_negative']:.3f} | {c['R_mse']:.4f}{nz(c['near_zero_mse'])} | {c['R_mmd']:.4f}{nz(c['near_zero_mmd'])} | "
            f"{c['g_mse_times_normU_over_K']:.3e} | {c['g_mmd_times_normU_over_K']:.3e} | {c['rel_g_mse_over_g_mmd']:.3e} | {dr['along_g_mmd']['rel_dK_mse']:+.4f} / {dr['along_g_mmd']['rel_dK_mmd']:+.4f} | {dr['along_g_mse']['rel_dK_mse']:+.4f} / {dr['along_g_mse']['rel_dK_mmd']:+.4f} |")


def report():
    HDR = ['| seed | arm | K_mse | K_mmd | state cos median [IQR] | state frac neg | state stacked cos | ctrl cos | sign | per-sample ctrl cos median / frac neg | R_mse | R_mmd | |g_mse||U|/K_mse | |g_mmd||U|/K_mmd | |g_mse|/|g_mmd| | step along -g_mmd: rel dK_mse / dK_mmd | step along -g_mse: rel dK_mse / dK_mmd |', '|' + '---|' * 17]
    L = ['# E11 MSE vs MMD costate / control-gradient alignment (EDM2-S guid-fid N4, EMA controls, 256 held-out test noises 3000000-3000255)', '',
         'Teacher x_ref = EDM2 Heun 64 steps (127 NFE), rho 7, sigma_N = 0 (refs_ours test.pt; same teacher as the MSE training target calib.pt). K_mse = mean sq latent error vs x_ref; K_mmd = mmd_patch fp64.',
         'U = A4no2 coordinates (log a_1..a_N, free B entries). R_K = ||sum_i g_K^(i)|| / sum_i ||g_K^(i)|| (E1 convention). NEAR-ZERO = R_K < 1/sqrt(256) = 0.0625 or |g| |U| / K < 1e-2: cosines involving that aggregate gradient are unreliable.',
         'Directional steps along -g/|g| over the free set, eps = 0.01 K_own / |g_own| (eps per cell in results.json).', '']
    res = {}
    for f in sorted(E11.glob('seed*.json')):
        res[f.stem] = json.load(open(f))
    secs = (('Fixed endpoint (mmd_fixed vs mse_fixed), 9 free params (log a_N excluded)', ('mmd_fixed', 'mse_fixed'), 'control_space_free'),
            ('Free endpoint (mmd_free vs mse_free), 10 params', ('mmd_free', 'mse_free'), 'control_space_free'),
            ('Fixed-endpoint arms with log a_N included (10 params)', ('mmd_fixed', 'mse_fixed'), 'control_space_all_incl_aN'))
    for title, arms, sp in secs:
        L += [f'## {title}', ''] + HDR
        for arm in arms:
            for d in res.values():
                if arm in d:
                    L.append(row(d[arm], sp))
        L += ['', '| arm | metric | mean +- sd over seeds (n) |', '|---|---|---|']
        for arm in arms:
            rs = [d[arm] for d in res.values() if arm in d]
            mets = dict(state_cos_median=[r['state_space']['per_sample_cos']['median'] for r in rs], state_stacked_cos=[r['state_space']['stacked_cos'] for r in rs], ctrl_cos=[r[sp]['cos'] for r in rs],
                        ctrl_inner_sign=[r[sp]['inner_sign'] for r in rs], R_mse=[r[sp]['R_mse'] for r in rs], R_mmd=[r[sp]['R_mmd'] for r in rs], g_mse_over_g_mmd=[r[sp]['rel_g_mse_over_g_mmd'] for r in rs],
                        scaled_ratio=[r[sp]['rel_scaled']['g_mse_over_Kmse'] / r[sp]['rel_scaled']['g_mmd_over_Kmmd'] for r in rs])
            for m, v in mets.items():
                L.append(f"| {arm} | {m} | {np.mean(v):.4g} +- {np.std(v, ddof=1) if len(v) > 1 else float('nan'):.3g} ({len(v)}) |")
        L.append('')
    json.dump(res, open(E11 / 'results.json', 'w'), indent=1)
    (E11 / 'README.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['run', 'report'])
    pa.add_argument('--seed', type=int)
    a = pa.parse_args()
    run(a.seed) if a.cmd == 'run' else report()
