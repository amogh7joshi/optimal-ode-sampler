"""FID-10k (same pairs as fid_job.py), held-out MSE on the 1000 test pairs and 8 panel images for one lambda arm."""
import json
import time
from dataclasses import dataclass

import numpy as np
import torch
import tyro
from PIL import Image

from dist_common import OUT
from sit_common import PANEL_CLASSES, decode, fid_of, load_model, load_vae, make_pairs, sample, ROOT


@dataclass
class Args:
    lam: float = 1.0
    batch: int = 125


def main(args: Args):
    ctrl = json.load(open(f'{OUT}/controls/lam{args.lam:g}.json'))
    h, c = np.array(ctrl['h']), np.array(ctrl['c'])
    net, vae = load_model(), load_vae()
    refs = torch.load(f'{ROOT}/refs.pt')
    test, panel = refs['test'], refs['panel']
    mse = (sample(net, test['noise'], test['y'], h, c, args.batch) - test['ref']).pow(2).flatten(1).mean(1)
    for cls, im in zip(PANEL_CLASSES, decode(vae, sample(net, panel['noise'], panel['y'], h, c, 8))):
        Image.fromarray(im.permute(1, 2, 0).numpy()).save(f'{OUT}/panel_imgs/lam{args.lam:g}_c{cls}.png')
    t0 = time.time()
    noise, y = make_pairs(2, 10000, balanced=True)
    fid = fid_of(decode(vae, sample(net, noise, y, h, c, args.batch)))
    print(f'lambda {args.lam:g} mse {float(mse.mean()):.5f} fid10k {fid:.3f} {time.time() - t0:.0f}s', flush=True)
    json.dump(dict(lam=args.lam, h=h.tolist(), c=c.tolist(), mse=float(mse.mean()), mse_std=float(mse.std()), fid=fid), open(f'{OUT}/results/lam{args.lam:g}.json', 'w'))


if __name__ == '__main__':
    main(tyro.cli(Args))
