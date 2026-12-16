"""SiT-XL/2 (cfg 1.375 all-channel) FINAL B N4 s123 EMA samples for parrot and dog classes, 24 seeds each, from the eval noise set (noise index seed*1000 + class), as labelled option panels."""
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
sc = ff.sc
CLASSES = {88: 'macaw', 89: 'cockatoo', 90: 'lorikeet', 87: 'african_grey', 207: 'golden_retriever', 263: 'corgi', 258: 'samoyed', 250: 'husky'}
SEEDS = list(range(24))
CTL = OC / 'final_ours/sit/controls/B_N4_s123_ema.json'
net, vae = sc.load_model(), sc.load_vae()
noise_all, y_all = sc.make_pairs(20, 50000, balanced=True)
p = json.load(open(CTL))
a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device='cuda') for k in ('a', 'B', 'tau'))
(OUT / 'single').mkdir(parents=True, exist_ok=True)
for c, name in CLASSES.items():
    ii = [s * 1000 + c for s in SEEDS]
    assert all(int(y_all[i]) == c for i in ii)
    with torch.no_grad():
        z = ff.tab_rollout(sc.velocity, net, noise_all[ii].cuda(), y_all[ii].cuda(), a, B, tau)
    img = sc.decode(vae, z.float().cpu()).permute(0, 2, 3, 1).numpy().astype(np.uint8)
    tiles = []
    for s, im in zip(SEEDS, img):
        Image.fromarray(im).save(OUT / 'single' / f'sit_ours_N4_cls{c}_{name}_seed{s}.png')
        t = Image.fromarray(im).copy()
        ImageDraw.Draw(t).text((6, 4), f'seed {s}', fill=(255, 255, 0))
        tiles.append(np.asarray(t))
    rows = [np.concatenate(tiles[r * 6:(r + 1) * 6], axis=1) for r in range(4)]
    Image.fromarray(np.concatenate(rows, axis=0)).save(OUT / f'panel_sit_ours_N4_cls{c}_{name}.png')
    print('done', c, name, flush=True)
json.dump(dict(model='SiT-XL/2 256, cfg 1.375 all-channel', sampler='FINAL B N4 s123 EMA (4 NFE)', control=str(CTL), noise='sit_common.make_pairs(20, 50000, balanced=True), index seed*1000+class (the FID-50k eval noises)', classes=CLASSES, seeds=SEEDS), open(OUT / 'manifest.json', 'w'), indent=1)
