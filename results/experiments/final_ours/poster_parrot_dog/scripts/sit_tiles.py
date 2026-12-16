"""Unlabelled 256 px tiles (SiT-XL/2, cfg 1.375 all-channel, same eval noise as the compare grids): ref Euler 250, ours / UniPC3 / AB3 at N3 and N4, for (class 90, seed 10) and (class 901, seed 0)."""
import os
import sys
import json
from pathlib import Path
os.environ['SIT_GUIDANCE'] = 'g1375c4'
OC = Path('.')
OUT = OC / 'final_ours/poster_parrot_dog/compare/tiles'
for d in ('final_ours/poster_parrot_dog/scripts', 'sit_xl2/final_ours/scripts', 'sit_xl2/bench/scripts', 'sit_xl2/scripts', 'sit_xl2/adm_eval/scripts', 'sit_xl2/distribution/scripts', 'flowdcn/scripts'):
    sys.path.insert(0, str(OC / d))
import numpy as np
import torch
from PIL import Image
import final_flow as ff  # noqa: E402
import gen_arm as ga  # noqa: E402
sc = ff.sc
CFG = 1.375
PICKS = [(90, 10), (901, 0)]
ARMS = [('ref250', 'euler_N250', None)] + [(m, arm, n) for n in (3, 4) for m, arm in (('ours', 'OURS'), ('unipc3', 'unipc3_N'), ('ab3', 'ab3_N'))]
net, vae = sc.load_model(), sc.load_vae()
noise_all, y_all = sc.make_pairs(20, 50000, balanced=True)
OUT.mkdir(parents=True, exist_ok=True)
ii = [s * 1000 + c for c, s in PICKS]
assert [int(y_all[i]) for i in ii] == [c for c, _ in PICKS]
x, y = noise_all[ii].cuda(), y_all[ii].cuda()
with torch.no_grad():
    for name, arm, n in ARMS:
        if arm == 'OURS':
            p = json.load(open(OC / f'final_ours/sit/controls/B_N{n}_s123_ema.json'))
            a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device='cuda') for k in ('a', 'B', 'tau'))
            z = ff.tab_rollout(sc.velocity, net, x, y, a, B, tau)
        else:
            spec = ga.arm_spec(arm if n is None else f'{arm}{n}')
            z = ga.run_solver(net, x, y, spec[0], spec[1], CFG, True) if isinstance(spec[0], str) else ga.multistep(net, x, y, *spec, CFG, True)
        img = sc.decode(vae, z.float().cpu()).permute(0, 2, 3, 1).numpy().astype(np.uint8)
        for k, (c, s) in enumerate(PICKS):
            Image.fromarray(img[k]).save(OUT / (f'cls{c}_ref250.png' if n is None else f'cls{c}_{name}_N{n}.png'))
        print('done', name, n, flush=True)
