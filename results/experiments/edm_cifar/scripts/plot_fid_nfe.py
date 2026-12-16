"""Phase B readout chart: FID-50k vs NFE on EDM CIFAR-10 for ours (validation-selected) and the strongest baselines; writes readout/fid_vs_nfe.png."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERIES = [
    ('ours_mmd', 'Ours (MMD only)', '#257de0', '-', 'o'),
    ('ours_mse', 'Ours (MSE only)', '#257de0', '--', 'o'),
    ('GAS', 'GAS (released)', '#f47230', '-', 's'),
    ('GS', 'GS (released)', '#f47230', '--', 's'),
    ('BezierFlow', 'BezierFlow (trained, official code)', '#00b894', '-', '^'),
    ('AMED-Plugin-iPNDM', 'AMED-Plugin (released, uses AFS)', '#f2a600', '-', 'D'),
    ('LD3', 'LD3 (trained, official code)', '#ee7fac', '-', 'v'),
    ('ipndm', 'iPNDM (classical, best fixed solver)', '#008a17', '-', 'P'),
]

rows = json.load(open(f'{E}/readout/summary.json'))
fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
for key, label, color, ls, mk in SERIES:
    pts = sorted((r['nfe'], r['fid']) for r in rows if r['method'] == key and r['fid'] is not None and 3 <= r['nfe'] <= 10)
    if not pts:
        continue
    x, y = zip(*pts)
    ax.plot(x, y, ls=ls, color=color, lw=2, marker=mk, ms=7, mec='white', mew=1.2, label=label)
ax.set_yscale('log')
ax.set_xticks([3, 4, 5, 6, 8, 10])
ax.set_xlim(2.7, 10.3)
ax.set_xlabel('NFE (network evaluations per image)')
ax.set_ylabel('FID-50k (lower is better, log scale)')
ax.set_title('EDM CIFAR-10 (unconditional): FID vs NFE, all run locally, same checkpoint and FID code', fontsize=10)
ax.grid(True, which='both', color='#e6e6e6', lw=0.6)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc='upper right')
fig.tight_layout()
fig.savefig(f'{E}/readout/fid_vs_nfe.png')
print('saved')
