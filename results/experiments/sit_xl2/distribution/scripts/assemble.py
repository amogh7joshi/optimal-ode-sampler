"""summary.json, tradeoff.png and samples_N5.png from the lambda arms and the existing euler / ab2 / optimal N=5 numbers."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from dist_common import OUT
from sit_common import PANEL_CLASSES, ROOT

EXACT_FID = 8.07


def main():
    base = json.load(open(f'{ROOT}/summary.json'))['results']
    pts = {k: dict(mse=base[f'{k}_N5']['mse'], fid=base[f'{k}_N5']['fid']) for k in ('euler', 'ab2')}
    pts['lambda 0'] = dict(mse=base['optimal_N5']['mse'], fid=base['optimal_N5']['fid'])
    for lam in (1, 10):
        r = json.load(open(f'{OUT}/results/lam{lam}.json'))
        pts[f'lambda {lam}'] = dict(mse=r['mse'], fid=r['fid'], h=r['h'], c=r['c'])
    json.dump(pts, open(f'{OUT}/summary.json', 'w'), indent=1)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for k, v in pts.items():
        ax.plot(v['mse'], v['fid'], 'o', label=k)
    ax.axhline(EXACT_FID, ls='--', color='gray', label='exact solver')
    ax.set_xlabel('held-out latent MSE to exact solver')
    ax.set_ylabel('FID-10k')
    ax.set_xscale('log')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{OUT}/panels/tradeoff.png', dpi=140)
    rows = [('exact solver', f'{ROOT}/renders/N0/reference'), ('AB2', f'{ROOT}/renders/N5/ab2'), ('lambda 0', f'{ROOT}/renders/N5/optimal'),
            ('lambda 10', f'{OUT}/panel_imgs/lam10')]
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
