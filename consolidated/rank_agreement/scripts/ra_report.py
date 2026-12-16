"""Rank agreement of FID-50k with MMD2 / FD-DINOv2 / FID-5k per model (pooled and per N); writes README.md and figs/."""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau, spearmanr

O = Path('consolidated/rank_agreement')
MODELS = ['sit', 'results/experiments/flowdcn', 'edm2', 'cifar', 'ffhq', 'afhq', 'dit']
METRICS = ['mmd2', 'fd', 'fid5k']
rows = [json.loads(l) for f in sorted(glob.glob(str(O / 'results/*.jsonl'))) for l in open(f)]
ok = [r for r in rows if 'error' not in r]
errs = [r for r in rows if 'error' in r]


def corr(rs, m):
    if len(rs) < 3:
        return float('nan'), float('nan')
    x, y = [r['fid50k'] for r in rs], [r[m] for r in rs]
    return spearmanr(x, y)[0], kendalltau(x, y)[0]


lines = ['# Rank agreement: FID-50k vs DINOv2-B MMD2 / FD / FID-5k on classical arms', '',
         'Each cell is Spearman / Kendall between the existing FID-50k and the metric computed on 5k regenerated samples. Pooled over all arms and N in {3,4,5,6,8,10}.', '',
         '| model | arms | MMD2 | FD-DINOv2 | FID-5k |', '|---|---|---|---|---|']
summary = {}
for m in MODELS:
    rs = [r for r in ok if r['model'] == m]
    cs = {k: corr(rs, k) for k in METRICS}
    summary[m] = cs
    lines.append(f'| {m} | {len(rs)} | ' + ' | '.join(f'{cs[k][0]:.2f} / {cs[k][1]:.2f}' for k in METRICS) + ' |')
lines += ['', '## Per N (Spearman, arms at that N)', '', '| model | N | arms | MMD2 | FD-DINOv2 | FID-5k |', '|---|---|---|---|---|---|']
for m in MODELS:
    for n in sorted({r['n'] for r in ok if r['model'] == m}):
        rs = [r for r in ok if r['model'] == m and r['n'] == n]
        lines.append(f'| {m} | {n} | {len(rs)} | ' + ' | '.join(f'{corr(rs, k)[0]:.2f}' for k in METRICS) + ' |')
lines += ['', f'Failed items: {len(errs)}'] + [f'- {r["model"]} {r["arm"]}: {r["error"][:150]}' for r in errs]
(O / 'figs').mkdir(exist_ok=True)
for m in MODELS:
    rs = [r for r in ok if r['model'] == m]
    if not rs:
        continue
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for meth in sorted({r['method'] for r in rs}):
        sub = [r for r in rs if r['method'] == meth]
        ax.scatter([r['fid50k'] for r in sub], [max(r['mmd2'], 1e-6) for r in sub], label=meth, s=22)
        for r in sub:
            ax.annotate(str(r['n']), (r['fid50k'], max(r['mmd2'], 1e-6)), fontsize=6)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('FID-50k')
    ax.set_ylabel('MMD2 (DINOv2-B CLS vs teacher bank), 5k')
    ax.set_title(f'{m}: Spearman {summary[m]["mmd2"][0]:.2f}')
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(O / 'figs' / f'scatter_{m}.png', dpi=140)
    plt.close(fig)
fig, ax = plt.subplots(figsize=(7, 4))
for i, k in enumerate(METRICS):
    ax.bar(np.arange(len(MODELS)) + 0.27 * i, [summary[m][k][0] for m in MODELS], 0.27, label=k)
ax.set_xticks(np.arange(len(MODELS)) + 0.27, MODELS)
ax.set_ylabel('Spearman vs FID-50k')
ax.legend()
fig.tight_layout()
fig.savefig(O / 'figs' / 'spearman_summary.png', dpi=140)
(O / 'README.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
