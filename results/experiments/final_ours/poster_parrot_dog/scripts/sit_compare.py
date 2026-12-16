"""SiT-XL/2 (cfg 1.375 all-channel) method x NFE comparison on the parrot/dog option noises (index seed*1000 + class of the FID-50k eval set).
Columns: reference Euler 250 | ours (FINAL B s123 EMA) N3-6 | in-class DSS N3-6 | UniPC3 N3-6 | DPM++2M N3-6 | AB3 N3-6. Per class: one overview panel (all 24 seeds, 128 px tiles); per (class, seed): one full-res row panel."""
import os
import sys
import json
from pathlib import Path
os.environ['SIT_GUIDANCE'] = 'g1375c4'
OC = Path('.')
OUT = OC / 'final_ours/poster_parrot_dog'
for d in ('sit_xl2/final_ours/scripts', 'sit_xl2/bench/scripts', 'sit_xl2/scripts', 'sit_xl2/adm_eval/scripts', 'sit_xl2/distribution/scripts', 'flowdcn/scripts'):
    sys.path.insert(0, str(OC / d))
import numpy as np
import torch
from PIL import Image, ImageDraw
import final_flow as ff  # noqa: E402
import gen_arm as ga  # noqa: E402
sc = ff.sc
CFG = 1.375
ALL = {88: 'macaw', 89: 'cockatoo', 90: 'lorikeet', 87: 'african_grey', 207: 'golden_retriever', 263: 'corgi', 258: 'samoyed', 250: 'husky', 208: 'labrador', 235: 'german_shepherd', 254: 'pug', 259: 'pomeranian', 231: 'collie', 152: 'japanese_spaniel', 901: 'whiskey_jug'}
CLASSES = {c: ALL[c] for c in [int(v) for v in os.environ['CLS'].split(',')]}
SEEDS = [int(v) for v in os.environ['SEEDS'].split(',')] if os.environ.get('SEEDS') else list(range(48))
NS = (3, 4, 5, 6)
COLS = [('ref Euler250', 'euler_N250')] + [(f'{lab} N{n}', f'{key}{n}') for lab, key in (('ours', 'OURS'), ('DSS', 'ctl_dssgrid_sit_N'), ('UniPC3', 'unipc3_N'), ('DPM++2M', 'dpmpp2m_N'), ('AB3', 'ab3_N')) for n in NS]
net, vae = sc.load_model(), sc.load_vae()
noise_all, y_all = sc.make_pairs(20, 50000, balanced=True)


@torch.no_grad()
def run(arm, x, y):
    if arm.startswith('OURS'):
        p = json.load(open(OC / f'final_ours/sit/controls/B_N{arm[4:]}_s123_ema.json'))
        a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device='cuda') for k in ('a', 'B', 'tau'))
        return ff.tab_rollout(sc.velocity, net, x, y, a, B, tau)
    spec = ga.arm_spec(arm)
    if isinstance(spec[0], str):
        return ga.run_solver(net, x, y, spec[0], spec[1], CFG, True)
    return ga.multistep(net, x, y, *spec, CFG, True)


def label(im, text, size):
    t = Image.fromarray(im).resize((size, size), Image.LANCZOS) if size != im.shape[0] else Image.fromarray(im)
    d = ImageDraw.Draw(t)
    d.rectangle([0, 0, 7 * len(text) + 6, 14], fill=(0, 0, 0))
    d.text((3, 1), text, fill=(255, 255, 0))
    return np.asarray(t)


(OUT / 'compare').mkdir(parents=True, exist_ok=True)
METH = [('ours', 'OURS'), ('DSS', 'ctl_dssgrid_sit_N'), ('UniPC3', 'unipc3_N'), ('DPM++2M', 'dpmpp2m_N'), ('AB3', 'ab3_N')]
T = 160
for c, name in CLASSES.items():
    ii = [s * 1000 + c for s in SEEDS]
    imgs = {}
    for lab, arm in COLS:
        out = []
        for b in range(0, len(ii), 24):
            x, y = noise_all[ii[b:b + 24]].cuda(), y_all[ii[b:b + 24]].cuda()
            out.append(sc.decode(vae, run(arm, x, y).float().cpu()).permute(0, 2, 3, 1).numpy().astype(np.uint8))
        imgs[lab] = np.concatenate(out)
    for k, s in enumerate(SEEDS):
        blank = np.full((T, T, 3), 255, np.uint8)
        head = [label(imgs['ref Euler250'][k], 'ref 250', T)] + [label(blank, f'N={n}', T) for n in NS]
        rows = [np.concatenate(head, axis=1)]
        for mlab, _ in METH:
            rows.append(np.concatenate([label(blank, mlab, T)] + [label(imgs[f'{mlab} N{n}'][k], f'{mlab} N{n}', T) for n in NS], axis=1))
        Image.fromarray(np.concatenate(rows, axis=0)).save(OUT / 'compare' / f'grid_cls{c}_{name}_seed{s}.png')
    print('done', c, name, flush=True)
json.dump(dict(columns=[l for l, _ in COLS], arms=[a for _, a in COLS], cfg=CFG, ours_controls='final_ours/sit/controls/B_N{n}_s123_ema.json', dss='sit_xl2/controlled/controls/dssgrid_sit_N{n}.json (in-class DSS)',
               noise='make_pairs(20, 50000, balanced=True) index seed*1000+class', classes=CLASSES, seeds=SEEDS), open(OUT / 'compare_manifest.json', 'w'), indent=1)
