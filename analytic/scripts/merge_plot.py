"""Merge per-model result files into Z/results.json and draw eta-vs-NFE, singular spectra and LS-vs-trained coefficient figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

Z = Path('analytic')
FAMS = ['2v', '3v', 'full', '2v+t', '3v+t', 'full+t']
COLORS = {'2v': '#4C78A8', '3v': '#F58518', 'full': '#54A24B'}


def load():
    sit = {}
    for f in sorted(Z.glob('results_sit_*.json')):
        if 'check' not in f.name:
            sit.update(json.load(open(f)))
    return dict(sit=sit, edm=json.load(open(Z / 'results_edm.json')))


def ns_of(d):
    return sorted(int(k[1:]) for k in d if k.startswith('N'))


def eta_fig(res):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for r, model in enumerate(('sit', 'edm')):
        ns = ns_of(res[model])
        for c, cond in enumerate(('trained', 'uniform')):
            ax = axes[r, c]
            for fam in FAMS:
                base = fam.split('+')[0]
                ls = '--' if '+t' in fam else '-'
                ax.plot(ns, [res[model][f'N{n}'][cond]['families'][fam]['eta'] for n in ns], ls, marker='o', color=COLORS[base], label=f'{fam} calib')
                ax.plot(ns, [res[model][f'N{n}'][cond]['families'][fam]['test']['eta'] for n in ns], ls, marker='x', color=COLORS[base], alpha=0.5)
            ax.set_title(f'{model.upper()} | conditioned on {cond} trajectory (o calib, x held-out)')
            ax.set_xlabel('NFE N')
            ax.set_ylabel('eta = ||P_B r||^2 / ||r||^2')
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Z / 'figs/eta_vs_nfe.png', dpi=130)


def spectra_fig(res):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for r, model in enumerate(('sit', 'edm')):
        for c, n in enumerate(ns_of(res[model])):
            ax = axes[r, c]
            for fam in FAMS:
                sv = np.array(res[model][f'N{n}']['trained']['families'][fam]['sv'])
                ax.semilogy(np.arange(1, len(sv) + 1), sv / sv[0], '--' if '+t' in fam else '-', marker='o', color=COLORS[fam.split('+')[0]], label=fam)
            ax.set_title(f'{model.upper()} N={n} (trained cond.)')
            ax.set_xlabel('index')
            ax.set_ylabel('sigma_i / sigma_1')
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Z / 'figs/singular_spectra.png', dpi=130)


def coef_fig(res):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, model in zip(axes, ('sit', 'edm')):
        labels, tr, ls = [], [], []
        for n in ns_of(res[model]):
            d = res[model][f'N{n}']['trained']
            for k, col in enumerate(d['families']['3v']['cols']):
                labels.append(f'N{n} {col}')
                tr.append(d['trained_3v']['u'][k])
                ls.append(d['families']['3v']['u'][k])
        x = np.arange(len(labels))
        ax.bar(x - 0.2, tr, 0.4, label='end-to-end trained', color='#4C78A8')
        ax.bar(x + 0.2, ls, 0.4, label='exact final-step LS', color='#F58518')
        ax.set_xticks(x, labels, rotation=60, fontsize=8)
        ax.axhline(0, color='k', lw=0.5)
        ax.set_title(f'{model.upper()} final-row coefficients C[N-1, j]')
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Z / 'figs/coefficients_ls_vs_trained.png', dpi=130)


def main():
    res = load()
    json.dump(res, open(Z / 'results.json', 'w'), indent=1)
    eta_fig(res)
    spectra_fig(res)
    coef_fig(res)
    print('merged', {m: ns_of(res[m]) for m in res})


if __name__ == '__main__':
    main()
