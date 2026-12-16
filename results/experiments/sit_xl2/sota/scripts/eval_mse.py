"""Held-out latent MSE on the 1000 test pairs for one method at N=5/10/20, plus the N=5 panel tiles."""
import json
import os
from dataclasses import dataclass

import torch
import tyro
from PIL import Image

from sota_common import OUT, ROOT, sample_sota
from sit_common import PANEL_CLASSES, decode, load_model, load_vae


@dataclass
class Args:
    method: str = 'dpmpp2m'
    batch: int = 125


def main(args: Args):
    refs = torch.load(f'{ROOT}/refs.pt')
    test, panel = refs['test'], refs['panel']
    net = load_model()
    res = {}
    for n in (5, 10, 20):
        out = sample_sota(net, test['noise'], test['y'], args.method, n, args.batch)
        mse = (out - test['ref']).pow(2).flatten(1).mean(1)
        res[f'N{n}'] = dict(mse=float(mse.mean()), mse_std=float(mse.std()), n_test=len(mse))
        print(args.method, n, res[f'N{n}'], flush=True)
        if n == 5:
            imgs = decode(load_vae(), sample_sota(net, panel['noise'], panel['y'], args.method, n, 8))
            for cls, im in zip(PANEL_CLASSES, imgs):
                Image.fromarray(im.permute(1, 2, 0).numpy()).save(f'{OUT}/panel_imgs/{args.method}_c{cls}.png')
    json.dump(res, open(f'{OUT}/results/mse_{args.method}.json', 'w'), indent=1)


if __name__ == '__main__':
    main(tyro.cli(Args))
