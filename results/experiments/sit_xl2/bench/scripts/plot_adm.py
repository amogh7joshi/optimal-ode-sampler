"""SiT-XL/2 readout chart: ADM FID-50k vs NFE per guidance config (small multiples); writes readout/fid_vs_nfe_adm.png and prints the table."""
import json
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

S = 'sit_xl2'
TAGS = [('cfg1.375ch4', 'g1375c4', 'CFG 1.375, all 4 channels'), ('cfg1.5', 'g15c3', 'CFG 1.5, 3 channels'), ('cfg1ch4', 'nocfg', 'No guidance')]
SERIES = [
    ('ours_msemmd', 'Ours (MSE+MMD)', '#257de0', '-', 'o'),
    ('ours_mmd', 'Ours (MMD only)', '#257de0', ':', 'o'),
    ('ours_mse', 'Ours (MSE only)', '#257de0', '--', 'o'),
    ('dss', 'DSS (released coefficients)', '#f47230', '-', 's'),
    ('ab3', 'AB3', '#00b894', '-', '^'),
    ('unipc3', 'UniPC-3', '#f2a600', '-', 'D'),
    ('dpmpp2m', 'DPM-Solver++(2M), uniform-t grid', '#ee7fac', '-', 'v'),
    ('euler', 'Euler', '#008a17', '-', 'P'),
]
OLD15 = {'ours_msemmd': 'ctl_ours3_N{n}_dist', 'ours_mse': 'ctl_ours3_N{n}_fid', 'ours_mmd': 'ctl_e_mmdT_N{n}'}


def arm_name(key, gtag, n):
    if key.startswith('ours_'):
        if gtag == 'g15c3' and n in (3, 4, 5, 10):
            return OLD15[key].format(n=n)
        return f'ctl_{gtag}_{key[5:]}_N{n}'
    return f'dss{n}' if key == 'dss' else f'{key}_N{n}'


scores = json.load(open(f'{S}/adm_eval/scores_adm_all.json'))
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150, sharey=True)
for ax, (ftag, gtag, title) in zip(axes, TAGS):
    print('==', title)
    for key, label, color, ls, mk in SERIES:
        pts = [(n, scores[f'{arm_name(key, gtag, n)}_{ftag}']['fid']) for n in (2, 3, 4, 5, 6, 8, 10) if f'{arm_name(key, gtag, n)}_{ftag}' in scores]
        if not pts:
            continue
        print(f'  {label:30s}', ' '.join(f'N{n}:{f:.2f}' for n, f in pts))
        x, y = zip(*pts)
        ax.plot(x, y, ls=ls, color=color, lw=2, marker=mk, ms=6, mec='white', mew=1, label=label)
    ax.set_yscale('log')
    ax.set_xticks([2, 3, 4, 5, 6, 8, 10])
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('NFE (guided velocity evaluations per image)')
    ax.grid(True, which='both', color='#e6e6e6', lw=0.6)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel('FID-50k, OpenAI ADM evaluator (log scale)')
axes[0].legend(fontsize=8, frameon=False, loc='upper right')
fig.suptitle('SiT-XL/2 ImageNet-256: FID vs NFE under three guidance settings (all run locally, same 50k noise/label pairs)', fontsize=11)
fig.tight_layout()
fig.savefig(f'{S}/readout/fid_vs_nfe_adm.png')
