"""B5 readout chart: FID-50k per control/cost variant at NFE 4 and 6 (dot plot, terminal MSE vs MMD), with GS/GAS reference lines; fills readout/costs_table.md FID column."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARIANTS = [('base', 'Base (3-step history)'), ('f1', '+ time shift (F1)'), ('f2', '+ full history (F2)'), ('f3', '+ DPM++3M start (F3)'),
            ('f4', 'F1+F2+F3 (F4)'), ('b3_r1', 'Base + marginal MMD (R1)'), ('b3_r1w', 'Base + sensitivity-weighted R1 (R3)'), ('b3_r2', 'Base + noise-level cost (R2)'),
            ('f4_r1', 'F4 + R1'), ('f4_r1w', 'F4 + R3'), ('f4_r2', 'F4 + R2')]
BASE = {('mse', 4): 'ddim_mse_N4', ('mmd', 4): 'ddimlsnr_mmd_N4', ('mse', 6): 'ddim_mse_N6', ('mmd', 6): 'dpm2m_mmd_N6'}
REF = {4: (('GAS', 4.05), ('GS', 4.41)), 6: (('GAS', 2.49), ('GS', 2.55))}

fid = {}
for l in open(f'{E}/results.jsonl'):
    r = json.loads(l)
    fid[r['method']] = r['fid']


def name(v, obj, n):
    if v == 'base':
        return BASE[(obj, n)]
    if v.startswith(('b3_', 'f4_')):
        b, c = v.split('_')
        return f'{b}_{obj}_{c}_N{n}'
    return f'{v}_{obj}_N{n}'


fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=150, sharey=True)
ys = list(range(len(VARIANTS)))[::-1]
for ax, n in zip(axes, (4, 6)):
    for obj, color, mk, dy in (('mse', '#f47230', 's', 0.15), ('mmd', '#257de0', 'o', -0.15)):
        xs = [fid.get(f'ctl_{name(v, obj, n)}') for v, _ in VARIANTS]
        ax.scatter([x for x in xs if x], [y + dy for x, y in zip(xs, ys) if x], color=color, marker=mk, s=40, edgecolor='white', linewidth=1, zorder=3,
                   label=f'terminal {obj.upper()}')
    for (lab, v), ls in zip(REF[n], ('-', '--')):
        ax.axvline(v, color='#666666', ls=ls, lw=1)
        ax.text(v, len(VARIANTS) - 0.4, f' {lab} {v}', fontsize=7, color='#444444', rotation=90, va='top')
    ax.set_xscale('log')
    ax.set_title(f'NFE {n}', fontsize=10)
    ax.set_xlabel('FID-50k (lower is better, log scale)')
    ax.grid(True, axis='x', which='both', color='#e6e6e6', lw=0.6)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].set_yticks(ys)
axes[0].set_yticklabels([lab for _, lab in VARIANTS], fontsize=8)
axes[0].legend(fontsize=8, frameon=False, loc='lower right')
fig.suptitle('EDM CIFAR-10: our solver with richer controls (F) and intermediate costs (R); grey lines = released GAS / GS', fontsize=10)
fig.tight_layout()
fig.savefig(f'{E}/readout/costs_fid.png')
rows = []
for l in open(f'{E}/readout/costs_table.md'):
    if l.startswith('| ') and not l.startswith('| control') and l.rstrip().endswith('| |'):
        c = l.split('|')[1].strip()
        f = fid.get(f'ctl_{c}')
        l = l.rstrip()[:-2] + (f' {f:.2f} |' if f else ' missing |') + '\n'
    rows.append(l)
open(f'{E}/readout/costs_table.md', 'w').writelines(rows)
