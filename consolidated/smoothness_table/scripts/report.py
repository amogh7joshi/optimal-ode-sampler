"""README.md of the smoothness table: per model x feature net, mean and sd over draws of the per-draw median (IQR = mean of per-draw q25-q75), plus gradient-noise SE for the pixel models."""
import glob
import json

import numpy as np

D = 'consolidated/smoothness_table'
MODELS = ['edm2', 'sit', 'results/experiments/flowdcn', 'results/experiments/cifar10', 'ffhq', 'afhqv2']
LABEL = dict(edm2='EDM2-S 512', sit='SiT-XL/2', flowdcn='FlowDCN-XL', cifar10='EDM CIFAR-10', ffhq='EDM FFHQ-64', afhqv2='EDM AFHQv2-64')
NETS = ['dino224', 'dino112', 'dino_native', 'vgg16', 'ssl_r18', 'inception']
NLAB = dict(dino224='DINOv2-B@224', dino112='DINOv2-B@112', dino_native='DINOv2-B native', vgg16='VGG16 native', ssl_r18='SSL ResNet-18 native (CIFAR-trained)', inception='Inception-v3 pool3 299')
EPS = ['0.01', '0.03', '0.1']


def cell(draws, net, key):
    s = [d['nets'][net][key] for d in draws]
    med = np.array([x['median'] for x in s])
    sd = med.std(ddof=1) if len(med) > 1 else float('nan')
    return f'{med.mean():.3g} +-{sd:.2g} [{np.mean([x["q25"] for x in s]):.3g}-{np.mean([x["q75"] for x in s]):.3g}]'


def main():
    out = ['# Smoothness table', '',
           'Protocol = consolidated/regularity/README.md smooth_part, unchanged: 256 final states at the trained MMD N4 control, 16 unit Gaussian directions per state, d = eps*rms(x_N)*sqrt(D)*u, eps 0.01/0.03/0.1, medians over 4096 pairs. Features are L2-normalised for every net. 3 independent draws (state subset and direction seeds differ per draw).',
           'Cell = mean over draws of the per-draw median +-sd of that median over draws [mean per-draw q25-q75 over the 4096 pairs]. Latent models are decoded by the VAE first; "native" = decoded size (EDM2 512, SiT/FlowDCN 256, FFHQ/AFHQ 64, CIFAR 32), DINOv2 native = floor(side/14)*14 bicubic-resized (28/56/252/504). The SSL ResNet-18 is the SimCLR CIFAR-10 encoder, so it is out of distribution on every other model.', '']
    for m in MODELS:
        draws = [json.load(open(f)) for f in sorted(glob.glob(f'{D}/out/{m}_draw*.json'))]
        out += [f'## {LABEL[m]} ({len(draws)} draws)', '']
        if not draws:
            out += ['no results', '']
            continue
        out += ['| net | Lipschitz rel @' + ' / @'.join(EPS) + ' | nonlinearity @' + ' / @'.join(EPS) + ' |', '|---|---|---|']
        for n in NETS:
            lip = ' / '.join(cell(draws, n, f'lip_rel_eps{e}') for e in EPS)
            nl = ' / '.join(cell(draws, n, f'nonlin_eps{e}') for e in EPS)
            out.append(f'| {NLAB[n]} | {lip} | {nl} |')
        out.append('')
    out += ['## Gradient-noise SE at the final recipe init (DDIM tableau N4, results/experiments/final_ours/cifar/scripts/final_pixel.py)', '',
            'Controls = log a_1..a_N (w) and B (C); two halves of 500 calibration noises, SE = ||g_h1-g_h2||/2/||g_1000||; cos = cos(g_h1, g_h2). Cost = unbiased cubic MMD^2 vs the 2000-image bank in each net\'s feature space. One draw (calib noises 0-999).', '',
            '| net | ' + ' | '.join(LABEL[m] for m in ('results/experiments/cifar10', 'ffhq', 'afhqv2')) + ' |', '|---|---|---|---|']
    g = {m: json.load(open(f'{D}/out/{m}_grad.json'))['nets'] if glob.glob(f'{D}/out/{m}_grad.json') else {} for m in ('results/experiments/cifar10', 'ffhq', 'afhqv2')}
    for n in NETS:
        row = []
        for m in ('results/experiments/cifar10', 'ffhq', 'afhqv2'):
            r = g[m].get(n)
            row.append('n/a' if r is None else r.get('error', f"SE {r['se_all']:.3g} (w {r['se_w']:.3g}, C {r['se_C']:.3g}), cos {r['cos_all']:.3f}"))
        out.append(f'| {NLAB[n]} | ' + ' | '.join(row) + ' |')
    open(f'{D}/README.md', 'w').write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
