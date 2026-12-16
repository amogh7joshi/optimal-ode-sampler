"""Analytic Phase B merge: b_parts/*.json + results_b_validate.json -> results_b.json, figs (gram_*, spectra_b, block_angles, residual_alignment, linearisation), README Phase B section."""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

Z = Path('analytic')
FIG = Z / 'figs'
NS = (3, 4, 5, 10)
SERIES = [('sit', 'trained'), ('sit', 'init'), ('edm', 'trained'), ('edm', 'init')]
COL = {'T': '#1f77b4', 'B': '#ff7f0e', 'E': '#2ca02c', 'TB': '#d62728', 'TE': '#9467bd', 'TBE': '#111111'}


def key_of(p):
    return p['model'], p['ctl'], p['cond']


def radius(mags, errs, thr):
    """Largest grid magnitude with relative linearisation error <= thr at it and at every smaller grid magnitude (None if the smallest already fails)."""
    r = None
    for m, e in zip(mags, errs):
        if e > thr:
            break
        r = m
    return r


def by_n(parts, model, cond, f1=False):
    out = {}
    for p in parts.values():
        if p['model'] == model and p['cond'] == cond and p['ctl'].startswith('f1_') == f1:
            out[p['n']] = p
    return dict(sorted(out.items()))


def fig_gram(parts):
    for tag, model, f1 in (('sit', 'sit', False), ('edm', 'edm', False), ('edm_f1', 'edm', True)):
        for cond in ('trained', 'init'):
            sel = by_n(parts, model, cond, f1)
            if not sel:
                continue
            fig, axs = plt.subplots(1, len(sel), figsize=(4.6 * len(sel), 4.4), squeeze=False)
            for ax, (n, p) in zip(axs[0], sel.items()):
                c = np.array(p['corr'])
                im = ax.imshow(c, cmap='RdBu_r', vmin=-1, vmax=1)
                fs = 7 if n < 10 else 4
                ax.set_xticks(range(len(p['names'])), p['names'], rotation=90, fontsize=fs)
                ax.set_yticks(range(len(p['names'])), p['names'], fontsize=fs)
                for b in (len(p['blocks']['T']), len(p['blocks']['T']) + len(p['blocks']['B'])):
                    ax.axhline(b - 0.5, color='k', lw=0.8)
                    ax.axvline(b - 0.5, color='k', lw=0.8)
                ax.set_title(f"{p['ctl']} {cond}\n(xi block {'actual' if p['xi_is_control'] else 'hypothetical, at xi=0'})", fontsize=8)
            fig.colorbar(im, ax=axs[0].tolist(), shrink=0.8, label='D^-1/2 W D^-1/2')
            fig.savefig(FIG / f'gram_{tag}_{cond}.png', dpi=130, bbox_inches='tight')
            plt.close(fig)


def fig_spectra(parts):
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (model, cond) in zip(axs.ravel(), SERIES):
        for k, (n, p) in enumerate(by_n(parts, model, cond).items()):
            c = plt.cm.viridis(k / 3)
            ax.semilogy(p['spectra']['TB']['eig_corr'], '-o', color=c, ms=3, label=f'N{n} T+B (PR {p["spectra"]["TB"]["pr_corr"]:.1f})')
            ax.semilogy(p['spectra']['TBE']['eig_corr'], '--', color=c, lw=0.8, label=f'N{n} T+B+E')
        ax.set_title(f'{model} {cond}: eigenvalues of the normalised Gram', fontsize=9)
        ax.set_xlabel('index')
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / 'spectra_b.png', dpi=130)
    plt.close(fig)


def fig_angles(parts):
    pairs = ('T_vs_B', 'Blag2_vs_T_Blag1', 'TB_vs_E')
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (model, cond) in zip(axs.ravel(), SERIES):
        sel = by_n(parts, model, cond)
        for k, pr in enumerate(pairs):
            for n, p in sel.items():
                a = p['angles'].get(pr, [])
                ax.scatter([n + 0.15 * (k - 1)] * len(a), a, s=10, color=plt.cm.tab10(k), label=pr if n == min(sel) else None)
        ax.set_title(f'{model} {cond}: principal angles between block column spaces', fontsize=9)
        ax.set_xlabel('N')
        ax.set_ylabel('deg')
        ax.set_ylim(0, 92)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / 'block_angles.png', dpi=130)
    plt.close(fig)


def fig_align(parts):
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (model, cond) in zip(axs.ravel(), SERIES):
        sel = by_n(parts, model, cond)
        ns = list(sel)
        for s in ('T', 'B', 'E', 'TB', 'TBE'):
            ax.plot(ns, [sel[n]['align'][s]['eta'] for n in ns], '-o', color=COL[s], ms=3, label=f'{s} calib')
            ax.plot(ns, [sel[n]['align'][s]['test']['eta'] for n in ns], '--', color=COL[s], lw=0.8)
            ax.plot(ns, [sel[n]['align'][s]['per_sample_eta_mean'] for n in ns], ':', color=COL[s], lw=0.8)
        ax.set_title(f'{model} {cond}: share of terminal error in span(G)\n(solid calib fit, dashed held-out, dotted per-sample)', fontsize=9)
        ax.set_xlabel('N')
        ax.set_ylim(-0.02, 1.0)
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / 'residual_alignment.png', dpi=130)
    plt.close(fig)


def fig_lin(parts):
    models = [('sit', False), ('edm', False), ('edm', True)]
    fig, axs = plt.subplots(len(models), 4, figsize=(17, 11), squeeze=False)
    for r, (model, f1) in enumerate(models):
        for cnd, ls in (('trained', '-'), ('init', '--')):
            sel = by_n(parts, model, cnd, f1)
            for n, p in sel.items():
                ax = axs[r][NS.index(n) if not f1 else 0]
                for k, (dn, d) in enumerate(p['lin']['dirs'].items()):
                    ax.loglog(p['lin']['mags'], np.maximum(d['rel_err'], 1e-6), ls, color=plt.cm.tab10(k), marker='o', ms=2, label=f'{dn} @{cnd}')
                ax.axhline(0.1, color='gray', lw=0.5)
                ax.axhline(0.5, color='gray', lw=0.5)
                ax.set_title(f"{p['ctl'].split('_N')[0]} N{n} (dist trained-init {p['lin']['dist']:.2f})", fontsize=8)
                ax.set_xlabel('|du| (reduced coords)')
                ax.legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(FIG / 'linearisation.png', dpi=120)
    plt.close(fig)


def summary(parts):
    rows = {}
    for p in parts.values():
        lin = {d: dict(r10=radius(p['lin']['mags'], v['rel_err'], 0.1), r50=radius(p['lin']['mags'], v['rel_err'], 0.5), err_at_dist=v['rel_err'][-1]) for d, v in p['lin']['dirs'].items()}
        al = p['align']
        rows[f"{p['model']}/{p['ctl']}/{p['cond']}"] = dict(
            n=p['n'], M=p['M'], P=len(p['names']), mse_calib=p['mse_calib'], mse_test=p['mse_test'], actual_set=p['actual_set'],
            eta={s: [round(al[s]['eta'], 4), round(al[s]['test']['eta'], 4), round(al[s]['per_sample_eta_mean'], 4)] for s in al},
            grad_rel_TB=al['TB']['grad_rel'], pr_corr={s: round(p['spectra'][s]['pr_corr'], 2) for s in p['spectra']}, cond_corr={s: p['spectra'][s]['cond_corr'] for s in p['spectra']},
            near_null_TB=p['spectra']['TB']['near_null'][0], min_angle={k: round(min(v), 1) for k, v in p['angles'].items()}, max_angle={k: round(max(v), 1) for k, v in p['angles'].items()},
            lin_dist=p['lin']['dist'], lin_radius=lin, G_s=p['G_s'])
    return rows


def readme(rows, val):
    lines = ['## Phase B: terminal sensitivity G, linearisation, control Gram', '',
             'Controls p = [a (softmax logits projected on the complement of 1: the null direction is removed), C (free ours3 entries), xi (evaluation-time offsets)].',
             'xi is an actual control only for EDM f1_mse_N4; elsewhere the E block is a hypothetical extra control evaluated at xi = 0 (SiT t_eval = t_i + xi_i, EDM s_eval = s_i exp(xi_i)).',
             'Exact: G is the exact derivative of the fp32 rollout (forward-mode jvp, one per direction, through cached velocities/denoiser outputs and the time grid); validated vs vjp and central FD below.',
             'Exact (algebra): at a stationary point of the calib MSE, sum_i G_i^T e_i = 0, so the stacked first-order-correctable share of e is ~0 by construction; the per-sample share (sample-specific controls) is the informative quantity there.',
             'Local: everything derived from G (Gram, spectra, angles, eta) is first-order at the base control; the linearisation study gives the radius where it holds.',
             'Empirical: M samples (SiT 128 calib + 128 test for N3-5, 48 + 48 for N10; EDM 256 + 256), TF32 off everywhere, one random direction per block (seed 0), linearisation batch 16 (SiT) / 32 (EDM).', '',
             f'Validation (TF32 off): {json.dumps({k: dict(vjp_rel=v["checks"]["vjp_rel"], fd1e3_rel=v["checks"]["fd_0.001"]["rel_all"], fd1e3_colmax=v["checks"]["fd_0.001"]["rel_col_max"], tf32_jvp_rel=v["checks"]["jvp_tf32_vs_fp32_rel"]) for k, v in val.items()})}', '',
             '| run | M | eta TB calib/test/per-sample | eta TBE | PR corr TB | cond corr TB | min angle T-B | min angle TB-E | lin r10 / r50 toward other | dist |', '|---|---|---|---|---|---|---|---|---|---|']
    for k, r in sorted(rows.items()):
        lr = r['lin_radius']['toward_other']
        lines.append(f"| {k} | {r['M']} | {r['eta']['TB']} | {r['eta']['TBE']} | {r['pr_corr']['TB']} | {r['cond_corr']['TB']:.3g} | {r['min_angle'].get('T_vs_B')} | {r['min_angle'].get('TB_vs_E')} | "
                     f"{lr['r10'] and round(lr['r10'], 4)} / {lr['r50'] and round(lr['r50'], 4)} | {r['lin_dist']:.3f} |")
    txt = (Z / 'README.md').read_text()
    txt = txt.split('## Phase B')[0].rstrip() + '\n\n' + '\n'.join(lines) + '\n'
    (Z / 'README.md').write_text(txt)


def main():
    FIG.mkdir(exist_ok=True)
    parts = {key_of(p): p for p in (json.load(open(f)) for f in sorted(glob.glob(str(Z / 'b_parts/*.json'))))}
    val = json.load(open(Z / 'results_b_validate.json'))
    print('parts', sorted(parts))
    for f in (fig_gram, fig_spectra, fig_angles, fig_align, fig_lin):
        f(parts)
    rows = summary(parts)
    json.dump(dict(validate=val, summary=rows, parts={'/'.join(k): v for k, v in parts.items()}), open(Z / 'results_b.json', 'w'))
    readme(rows, val)
    for k, r in sorted(rows.items()):
        print(k, json.dumps({kk: r[kk] for kk in ('eta', 'pr_corr', 'min_angle', 'grad_rel_TB')}), {d: (v['r10'], v['r50']) for d, v in r['lin_radius'].items()}, flush=True)


if __name__ == '__main__':
    main()
