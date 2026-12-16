"""CPU analysis of the costate raw files: amplification, shared-covector propagation, cosine vs the reference costate, covector mixing, cache costate, control projections, trends vs N."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

NREF = 100
SHARED = ('ref_mse', 'ref_mmd', 'rand', 'eul3_mse')
ALLC = ('own_mse', 'own_mmd') + SHARED
NCOL = (3, 5, 10, 20)
COL = dict(euler='black', mse='tab:blue', mmd='tab:orange', ref='tab:green')
PAIRS = (('ref_mse', 'ref_mmd'), ('ref_mse', 'rand'), ('ref_mmd', 'rand'), ('eul3_mse', 'ref_mse'), ('own_mse', 'own_mmd'))
NAMES = [f'euler_N{n}' for n in NCOL] + [f'mse_N{n}' for n in (3, 5, 10)] + [f'mmd_N{n}' for n in (3, 5, 10)] + ['ref']


def fam(name):
    return 'ref' if name == 'ref' else name.split('_N')[0]


def nof(name):
    return NREF if name == 'ref' else int(name.split('_N')[1])


def load_raw(raw):
    cov = torch.load(raw / 'cov.pt')
    D = {}
    for name in NAMES:
        parts = sorted(raw.glob(f'bwd_{name}_*.pt'), key=lambda p: int(p.stem.split('_')[-1]))
        if parts:
            ps = [torch.load(p) for p in parts]
            d = dict(ps[0])
            for k in ('U', 'nrm', 'gh', 'gt', 'ghd', 'gC', 'cache'):
                d[k] = torch.cat([p[k] for p in ps], 1)
            D[name] = d
    return cov, D


def ci(d, c):
    return d['cn'].index(d['alias'].get(c, c))


def amp(d, c):
    n = d['nrm'][ci(d, c)].double()
    return (n / n[:, -1:]).numpy()


def q3(a):
    return np.quantile(a, [0.25, 0.5, 0.75], axis=0)


def ref_vec(dref, c, t):
    """Reference costate at time t, linear interpolation between neighbouring uniform-grid states (vectors rebuilt from unit direction x norm)."""
    k = ci(dref, c)
    j = int(min(max(np.floor(t * NREF), 0), NREF - 1))
    a = float(t * NREF - j)
    U, n = dref['U'][k].float(), dref['nrm'][k].float()
    return (1 - a) * n[:, j, None] * U[:, j] + a * n[:, j + 1, None] * U[:, j + 1]


def cos_ref(d, dref, c, cref=None):
    out = []
    for k, t in enumerate(d['t'].tolist()):
        u, r = d['U'][ci(d, c)][:, k].float(), ref_vec(dref, cref or c, t)
        out.append(((u * r).sum(-1) / (u.norm(dim=-1) * r.norm(dim=-1)).clamp(min=1e-30)).numpy())
    return np.stack(out, 1)


def pair_cos(d, c1, c2, k):
    u, v = d['U'][ci(d, c1)][:, k].float(), d['U'][ci(d, c2)][:, k].float()
    return ((u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1)).clamp(min=1e-30)).numpy()


def agree(g):
    g = g.double()
    m, a, s = g.mean(0), g.abs().mean(0), g.std(0)
    pos = (g > 0).double().mean(0)
    return dict(mean=m.tolist(), mabs=a.tolist(), coh=(m.abs() / a.clamp(min=1e-300)).tolist(), sign=torch.maximum(pos, 1 - pos).tolist(), snr=(m.abs() / s.clamp(min=1e-300)).tolist())


def controls(d, c):
    k = ci(d, c)
    gh, h = d['gh'][k].double(), d['dt'].double()
    tang = gh - gh.mean(1, keepdim=True)
    logit = h * (gh - (gh * h).sum(1, keepdim=True))
    return dict(h_tangent=agree(tang), logit=agree(logit), C=agree(d['gC'][k]) if d['gC'].shape[-1] else None, C_names=[f'C{i},{j}' for i, j in d['idx']],
                time_grid_share=float((d['gh'][k] - d['ghd'][k]).abs().mean() / d['gh'][k].abs().mean().clamp(min=1e-300)))


def band(ax, t, a, color, ls='-', label=None):
    q = q3(a)
    ax.plot(t, q[1], color=color, ls=ls, label=label, lw=1.5)
    ax.fill_between(t, q[0], q[2], color=color, alpha=0.15, lw=0)


def solvers_at(D, n):
    return [s for s in D if s != 'ref' and nof(s) == n]


def fig_grid(D, rows, fn, ylabel, path, logy=True, title_row=None):
    fig, axs = plt.subplots(len(rows), len(NCOL), figsize=(4 * len(NCOL), 3 * len(rows)), squeeze=False, sharex=True)
    for r, row in enumerate(rows):
        for cidx, n in enumerate(NCOL):
            ax = axs[r, cidx]
            for s in solvers_at(D, n) + (['ref'] if 'ref' in D else []):
                v = fn(D[s], row)
                if v is not None:
                    band(ax, D[s]['t'].numpy(), v, COL[fam(s)], '--' if s == 'ref' else '-', s)
            if logy:
                ax.set_yscale('log')
            ax.set_title(f'{title_row or ""}{row} | N={n}', fontsize=9)
            ax.grid(alpha=0.3)
            if r == len(rows) - 1:
                ax.set_xlabel('t_k (0 noise -> 1 data)')
            if cidx == 0:
                ax.set_ylabel(ylabel)
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def analyze(raw, figs):
    figs.mkdir(parents=True, exist_ok=True)
    cov, D = load_raw(raw)
    dref = D.get('ref')
    S = dict(m=cov['m'], solvers=list(D), terminal={s: dict(mse=float(cov['mse'][s].mean()), mmd=cov['mmd'][s]) for s in cov['mse']},
             covector_norm_median={c: float(torch.median(cov['shared'][c].flatten(1).norm(dim=1))) for c in SHARED}, task1={}, task2={}, task3={}, cache={})
    for s, d in D.items():
        S['task1'][s] = {c: dict(t=d['t'].tolist(), q=q3(amp(d, c)).tolist()) for c in ('own_mse', 'own_mmd')}
        t2 = dict(amp0={c: float(np.median(amp(d, c)[:, 0])) for c in ALLC}, pair_cos={})
        for c1, c2 in PAIRS:
            t2['pair_cos'][f'{c1}|{c2}'] = dict(k0=float(np.median(pair_cos(d, c1, c2, 0))), kN=float(np.median(pair_cos(d, c1, c2, -1))))
        if dref is not None and s != 'ref':
            t2['cos_ref'] = {c: q3(cos_ref(d, dref, c)).tolist() for c in SHARED}
            t2['cos_ref_own'] = {c: q3(cos_ref(d, dref, c, 'ref_' + c[4:])).tolist() for c in ('own_mse', 'own_mmd')}
        S['task2'][s] = t2
        if s != 'ref':
            S['task3'][s] = {c: controls(d, c) for c in ('own_mse', 'own_mmd')}
            S['cache'][s] = {c: [np.median((d['cache'][ci(d, c)][:, :, lag] / d['nrm'][ci(d, c)]).numpy(), 0).tolist() for lag in (0, 1)] for c in ('own_mse', 'own_mmd')}
    json.dump(S, open(figs.parent / f'summary_{raw.name}.json', 'w'))
    fig_grid(D, ('own_mse', 'own_mmd'), amp, '||lam_k|| / ||lam_N|| (median, IQR)', figs / 'amp_own.png')
    fig_grid(D, SHARED, amp, '||lam_k|| / ||lam_N||', figs / 'amp_shared.png', title_row='shared covector ')
    if dref is not None:
        fig_grid({k: v for k, v in D.items() if k != 'ref'}, SHARED, lambda d, c: cos_ref(d, dref, c), 'cos(lam_k, lam_ref(t_k))', figs / 'cos_ref.png', logy=False, title_row='shared covector ')
    fig_mixing(D, S, figs / 'covector_mixing.png')
    fig_cache(D, figs / 'cache.png')
    fig_controls(D, S, figs / 'controls.png')
    fig_vs_n(D, S, figs / 'vs_N.png')
    write_summary(S, figs.parent / f'summary_{raw.name}.txt')


def fig_mixing(D, S, path):
    names = list(D)
    fig, axs = plt.subplots(2, 1, figsize=(max(10, len(names) * 1.2), 8))
    w = 0.8 / len(ALLC)
    for j, c in enumerate(ALLC):
        axs[0].bar(np.arange(len(names)) + j * w, [S['task2'][s]['amp0'][c] for s in names], w, label=c)
    axs[0].set_yscale('log')
    axs[0].set_ylabel('median ||lam_0|| / ||lam_N||')
    w = 0.8 / len(PAIRS)
    for j, (c1, c2) in enumerate(PAIRS):
        key = f'{c1}|{c2}'
        axs[1].bar(np.arange(len(names)) + j * w, [S['task2'][s]['pair_cos'][key]['k0'] for s in names], w, label=f'{key} at t=0')
        axs[1].scatter(np.arange(len(names)) + j * w, [S['task2'][s]['pair_cos'][key]['kN'] for s in names], marker='_', color='k', s=60)
    axs[1].set_ylabel('median cos between costates of two covectors\n(bars t=0, ticks t=1)')
    for ax in axs:
        ax.set_xticks(np.arange(len(names)) + 0.4)
        ax.set_xticklabels(names, rotation=30, fontsize=8)
        ax.legend(fontsize=7, ncol=3)
        ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_cache(D, path):
    fig, axs = plt.subplots(2, 3, figsize=(12, 6), squeeze=False)
    for r, c in enumerate(('own_mse', 'own_mmd')):
        for k, n in enumerate((3, 5, 10)):
            ax = axs[r, k]
            for s in solvers_at(D, n):
                d = D[s]
                for lag, ls in ((0, '-'), (1, '--')):
                    ax.plot(d['t'].numpy(), np.median((d['cache'][ci(d, c)][:, :, lag] / d['nrm'][ci(d, c)]).numpy(), 0), color=COL[fam(s)], ls=ls, label=f'{s} v_(k-{lag + 1})')
            ax.set_title(f'{c} | N={n}', fontsize=9)
            ax.set_xlabel('t_k')
            ax.set_ylabel('median ||cache costate|| / ||lam_k||')
            ax.grid(alpha=0.3)
            ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_controls(D, S, path):
    rows = (('h_tangent', 'coh', '|mean|/mean|.| dJ/dh (tangent)'), ('h_tangent', 'share', 'share of mean|dJ/dh| at step k'), ('h_tangent', 'sign', 'sign agreement dJ/dh'),
            ('C', 'coh', '|mean|/mean|.| dJ/dC'), ('C', 'sign', 'sign agreement dJ/dC'))
    fig, axs = plt.subplots(len(rows), len(NCOL), figsize=(4 * len(NCOL), 2.6 * len(rows)), squeeze=False)
    for r, (blk, stat, lab) in enumerate(rows):
        for k, n in enumerate(NCOL):
            ax = axs[r, k]
            for s in solvers_at(D, n):
                for c, ls, mk in (('own_mse', '-', 'o'), ('own_mmd', '--', 's')):
                    st = S['task3'][s][c][blk]
                    if st is None:
                        continue
                    y = np.array(st['mabs']) / np.sum(st['mabs']) if stat == 'share' else np.array(st[stat])
                    ax.plot(np.arange(len(y)), y, color=COL[fam(s)], ls=ls, marker=mk, ms=3, label=f'{s} {c[4:]} cost')
            ax.set_title(f'{lab} | N={n}', fontsize=8)
            ax.set_xlabel('step k' if blk != 'C' else 'C entry (row-major over (k,j), j=k-1,k-2)')
            ax.grid(alpha=0.3)
            if r == 0:
                ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_vs_n(D, S, path):
    fig, axs = plt.subplots(1, 4, figsize=(18, 4))
    for f in ('euler', 'mse', 'mmd'):
        ss = [s for s in D if fam(s) == f]
        ns = [nof(s) for s in ss]
        for c, ls in (('own_mse', '-'), ('own_mmd', '--'), ('rand', ':')):
            axs[0].plot(ns, [S['task2'][s]['amp0'][c] for s in ss], color=COL[f], ls=ls, marker='o', label=f'{f} {c}')
            if 'cos_ref' in S['task2'][ss[0]] if ss else False:
                if c != 'own_mse' and c != 'own_mmd':
                    axs[1].plot(ns, [S['task2'][s]['cos_ref'][c][1][0] for s in ss], color=COL[f], ls=ls, marker='o', label=f'{f} {c}')
        for c, ls in (('own_mse', '-'), ('own_mmd', '--')):
            axs[2].plot(ns, [np.mean(S['task3'][s][c]['h_tangent']['coh']) for s in ss], color=COL[f], ls=ls, marker='o', label=f'{f} {c[4:]} cost')
            axs[3].plot(ns, [np.mean(S['task3'][s][c]['C']['coh']) for s in ss], color=COL[f], ls=ls, marker='o', label=f'{f} {c[4:]} cost')
        if ss and 'cos_ref' in S['task2'][ss[0]]:
            axs[1].plot(ns, [S['task2'][s]['cos_ref']['ref_mmd'][1][0] for s in ss], color=COL[f], ls='--', marker='o', label=f'{f} ref_mmd')
    if 'ref' in D:
        for c, ls in (('own_mse', '-'), ('own_mmd', '--'), ('rand', ':')):
            axs[0].axhline(S['task2']['ref']['amp0'][c], color=COL['ref'], ls=ls, label=f'ref (Heun {NREF}) {c}')
    for ax, (yl, t) in zip(axs, (('median ||lam_0||/||lam_N||', 'amplification to t=0'), ('median cos(lam_0, lam_ref(0))', 'agreement with reference costate at t=0'),
                                 ('mean over steps of coherence', 'dJ/dh tangent coherence'), ('mean over entries of coherence', 'dJ/dC coherence'))):
        ax.set_xlabel('N (NFE for Euler/learned)')
        ax.set_ylabel(yl)
        ax.set_title(t, fontsize=9)
        ax.set_xscale('log')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    axs[0].set_yscale('log')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def r3(v):
    return [round(float(x), 3) for x in v]


def write_summary(S, path):
    L = [f"M={S['m']} held-out test noises (refs_test_g1375c4, first M); solvers {S['solvers']}", 'terminal: ' + ', '.join(f"{s} mse={v['mse']:.4g} mmd={v['mmd']:.3g}" for s, v in S['terminal'].items()),
         'shared covector median norms: ' + str({k: round(v, 6) for k, v in S['covector_norm_median'].items()}), '', '[task1] median (IQR) ||lam_k||/||lam_N|| per step, own covectors']
    for s, d in S['task1'].items():
        for c, v in d.items():
            sl = slice(None, None, 10) if s == 'ref' else slice(None)
            L.append(f"{s:10s} {c}: t={r3(v['t'][sl])} med={r3(v['q'][1][sl])} q25={r3(v['q'][0][sl])} q75={r3(v['q'][2][sl])}")
    L += ['', '[task2] median ||lam_0||/||lam_N|| per covector; pairwise cos at t=0 (t=1); cos with reference costate at t=0 (median, IQR)']
    for s, d in S['task2'].items():
        L.append(f"{s:10s} amp0 " + ' '.join(f'{c}={v:.3g}' for c, v in d['amp0'].items()))
        L.append(f"{'':10s} paircos " + ' '.join(f"{k}={v['k0']:.3f}({v['kN']:.3f})" for k, v in d['pair_cos'].items()))
        if 'cos_ref' in d:
            L.append(f"{'':10s} cos_ref(t=0) " + ' '.join(f'{c}={v[1][0]:.3f}[{v[0][0]:.3f},{v[2][0]:.3f}]' for c, v in d['cos_ref'].items()))
            L.append(f"{'':10s} cos_ref per step: " + ' '.join(f'{c}={r3(v[1])}' for c, v in d['cos_ref'].items()))
            L.append(f"{'':10s} own-cost vs ref-cost costate cos per step: " + ' '.join(f'{c}={r3(v[1])}' for c, v in d['cos_ref_own'].items()))
    L += ['', '[cache] median ||partial cache costate (v_{k-1}, v_{k-2})|| / ||lam_k|| per boundary k']
    for s, d in S['cache'].items():
        if fam(s) != 'euler':
            L.append(f"{s:10s} " + ' '.join(f'{c}: lag1={r3(v[0])} lag2={r3(v[1])}' for c, v in d.items()))
    L += ['', '[task3] per-coordinate stats over samples (h: dJ/dh full incl. time-grid term, projected to the simplex tangent; C: ours3 entries)']
    for s, d in S['task3'].items():
        for c, v in d.items():
            h = v['h_tangent']
            L.append(f"{s:10s} {c}: h coh={r3(h['coh'])} sign={r3(h['sign'])} snr={r3(h['snr'])} mabs={[f'{x:.2e}' for x in h['mabs']]} time_grid_share={v['time_grid_share']:.3f}")
            if v['C'] is not None:
                L.append(f"{'':10s} {c}: C {v['C_names']} coh={r3(v['C']['coh'])} sign={r3(v['C']['sign'])} snr={r3(v['C']['snr'])} mabs={[f'{x:.2e}' for x in v['C']['mabs']]}")
    Path(path).write_text('\n'.join(L) + '\n')
