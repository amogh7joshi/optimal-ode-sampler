"""FlowDCN dopri5 (tol 1e-5) refs mirroring sit_xl2/controlled/scripts/refs_guid.py: --part calib (seed 30 x1000) | val (seed 31 x256) | test (seed 1 x1000) | bank (2000 balanced seed-2 teacher images -> DINOv2 feats, --half 0|1 of 1000)."""
import os
import sys
import time
from dataclasses import dataclass

os.environ['SIT_GUIDANCE'] = 'g1375c4'
sys.path.insert(0, 'flowdcn/scripts')
sys.path.insert(0, 'sit_xl2/scripts')
sys.path.insert(0, 'sit_xl2/distribution/scripts')

import torch
import tyro

import flowdcn_common as fc
import sit_common as sc
from dist_common import N_BANK, dino_feats, load_dino

C = f'{fc.F}/controlled'
SETS = dict(calib=(30, 1000), val=(31, 256), test=(1, 1000))
sc.velocity = fc.velocity


@dataclass
class Args:
    part: str = 'calib'
    half: int = 0
    batch: int = 125


def main(args: Args):
    net = fc.load_model()
    t0 = time.time()
    if args.part == 'bank':
        noise, y = sc.make_pairs(2, 10000, balanced=True)
        sl = slice(args.half * N_BANK // 2, (args.half + 1) * N_BANK // 2)
        z, nfe = sc.reference(net, noise[sl], y[sl], 1e-5, args.batch)
        imgs = sc.decode(sc.load_vae(), z)
        dino = load_dino()
        feats = torch.cat([dino_feats(dino, imgs[i:i + 100].to(fc.DEV).float() / 255) for i in range(0, len(imgs), 100)]).cpu()
        torch.save(feats, f'{C}/bank_part{args.half}.pt')
    else:
        seed, n = SETS[args.part]
        noise, y = sc.make_pairs(seed, n)
        ref, nfe = sc.reference(net, noise, y, 1e-5, args.batch)
        torch.save({args.part: dict(noise=noise, y=y, ref=ref, nfe=nfe), 'tol': 1e-5}, f'{C}/refs_{args.part}.pt')
    print('done', args.part, args.half, 'nfe', nfe, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
