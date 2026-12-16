"""Section L report: smoothness table plus Spearman / Kendall of FID-50k vs MMD2 per feature net; writes README.md."""
import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

O = Path('consolidated/regularity_fnet')
BASE = Path('consolidated/rank_agreement/results')
NETS = ['ssl_r18_32', 'vgg16_lpips', 'dinov2s_112', 'dinov2b_112']
sm = {(d['model'], d['fnet']): d for d in (json.load(open(f)) for f in glob.glob(str(O / 'out/smooth_*.json')))}
rows = [json.loads(l) for f in sorted(glob.glob(str(O / 'results/*.jsonl'))) for l in open(f)]
base = [json.loads(l) for f in sorted(glob.glob(str(BASE / '*.jsonl'))) for l in open(f)]


def corr(rs, get):
    if len(rs) < 3:
        return 'n/a'
    x, y = [r['fid50k'] for r in rs], [get(r) for r in rs]
    return f'{spearmanr(x, y)[0]:.2f} / {kendalltau(x, y)[0]:.2f}'


lines = ['# Section L: feature-network smoothness screen on pixel models (no training)', '',
         'Smoothness: 256 final states at the trained MMD N4 control, 16 Gaussian directions (regularity.py smooth_part, unchanged). Rank: Spearman / Kendall of FID-50k vs MMD2 on 5k samples per classical arm (pooled over all arms and N). DINOv2-B@224 rows are the earlier baseline (nonlin from consolidated/regularity/README.md, rank from consolidated/rank_agreement).', '',
         '| model | feature net | nonlin@0.01 | nonlin@0.03 | nonlin@0.1 | Lip rel@0.01 | Lip rel@0.1 | arms | Spearman / Kendall |', '|---|---|---|---|---|---|---|---|---|']
for model, rk in (('results/experiments/cifar10', 'cifar'), ('ffhq', 'ffhq')):
    rs_b = [r for r in base if r['model'] == rk and 'error' not in r]
    lines.append(f'| {model} | dinov2b_224 (baseline) | see regularity README | | | | | {len(rs_b)} | {corr(rs_b, lambda r: r["mmd2"])} |')
    for n in NETS:
        d = sm.get((model, n))
        rs = [r for r in rows if r['model'] == rk and n in r.get('mmd2', {})]
        if d is None and not rs:
            continue
        nl = ' | '.join(f'{d[f"nonlin_eps{e}"]["median"]:.3f}' if d else 'n/a' for e in (0.01, 0.03, 0.1))
        lp = ' | '.join(f'{d[f"lip_rel_eps{e}"]["median"]:.3f}' if d else 'n/a' for e in (0.01, 0.1))
        lines.append(f'| {model} | {n} | {nl} | {lp} | {len(rs)} | {corr(rs, lambda r: r["mmd2"][n])} |')
(O / 'README.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
