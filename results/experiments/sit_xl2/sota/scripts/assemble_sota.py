"""Merge all samplers into summary.json, table.md, fid_vs_N.png, mse_vs_N.png and samples_N5.png."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from sota_common import METHODS, OUT, ROOT
from sit_common import PANEL_CLASSES

NS = (5, 10, 20)
EXACT_FID = 8.07
OURS = ('optimal',)


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    base = json.load(open(f'{ROOT}/summary.json'))['results']
    dist = json.load(open(f'{ROOT}/distribution/summary.json'))
    table = {s: {n: dict(mse=base[f'{s}_N{n}']['mse'], fid=base[f'{s}_N{n}'].get('fid')) for n in NS} for s in ('euler', 'ab2', 'optimal')}
    for m in METHODS:
        mse = load(f'{OUT}/results/mse_{m}.json') or {}
        table[m] = {n: dict(mse=mse.get(f'N{n}', {}).get('mse'), fid=(load(f'{OUT}/results/fid_{m}_N{n}.json') or {}).get('fid')) for n in NS}
    extra = {k: dict(mse=dist[k]['mse'], fid=dist[k]['fid']) for k in ('lambda 1', 'lambda 10')}
    json.dump(dict(table=table, optimal_lambda_N5=extra, exact_fid=EXACT_FID, gate=load(f'{OUT}/gate.json')), open(f'{OUT}/summary.json', 'w'), indent=1)
    f = lambda v, d: 'n/a' if v is None else f'{v:.{d}f}'
    lines = ['| sampler | ' + ' | '.join(f'MSE N={n} | FID N={n}' for n in NS) + ' |', '|' + '---|' * (1 + 2 * len(NS))]
    for s, r in table.items():
        lines.append(f'| {s} | ' + ' | '.join(f'{f(r[n]["mse"], 4)} | {f(r[n]["fid"], 2)}' for n in NS) + ' |')
    for k, v in extra.items():
        lines.append(f'| optimal {k} (N=5) | {f(v["mse"], 4)} | {f(v["fid"], 2)} | | | | |')
    lines.append(f'| exact solver | 0 | {EXACT_FID} | | | | |')
    open(f'{OUT}/table.md', 'w').write('\n'.join(lines) + '\n')
    for key, name, yl in (('fid', 'fid_vs_N', 'FID-10k vs ADM ref batch'), ('mse', 'mse_vs_N', 'held-out latent MSE to dopri5')):
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for s, r in table.items():
            ours = s in OURS
            ax.plot(NS, [np.nan if r[n][key] is None else r[n][key] for n in NS], 'o-', lw=3 if ours else 1.2, color='crimson' if ours else None, label=s)
        if key == 'fid':
            ax.axhline(EXACT_FID, color='k', ls='--', label='exact solver')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xticks(NS, [str(n) for n in NS])
        ax.set_xlabel('steps N (2 network evals each, CFG 1.5)')
        ax.set_ylabel(yl)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(f'{OUT}/panels/{name}.png', dpi=140)
        plt.close(fig)
    cand = {m: table[m][5]['mse'] for m in METHODS if table[m][5]['mse'] is not None}
    best = min(cand, key=cand.get)
    rows = [('exact solver', f'{ROOT}/renders/N0/reference'), (f'{best} (N=5)', f'{OUT}/panel_imgs/{best}'),
            ('ours lambda 10', f'{ROOT}/distribution/panel_imgs/lam10'), ('ours fidelity-only', f'{ROOT}/renders/N5/optimal')]
    label_w, head_h = 130, 22
    canvas = Image.new('RGB', (label_w + 256 * len(PANEL_CLASSES), head_h + 256 * len(rows)), 'white')
    draw = ImageDraw.Draw(canvas)
    for j, cls in enumerate(PANEL_CLASSES):
        draw.text((label_w + 256 * j + 4, 4), f'class {cls}', fill='black')
    for i, (name, prefix) in enumerate(rows):
        draw.text((4, head_h + 256 * i + 120), name, fill='black')
        for j, cls in enumerate(PANEL_CLASSES):
            canvas.paste(Image.open(f'{prefix}_c{cls}.png'), (label_w + 256 * j, head_h + 256 * i))
    canvas.save(f'{OUT}/panels/samples_N5.png')


if __name__ == '__main__':
    main()
