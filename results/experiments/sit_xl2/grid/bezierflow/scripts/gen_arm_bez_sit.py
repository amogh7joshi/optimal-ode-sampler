"""One 10k shard of the 50k balanced set (noise seed 20) through a BezierFlow affine control on SiT-XL/2 g1375c4; ADM features into sit_xl2/bench/feats_adm like gen_arm.py."""
import json
import os
import sys
from dataclasses import dataclass

os.environ.setdefault('SIT_GUIDANCE', 'g1375c4')
R = 'sit_xl2'
for p in (f'{R}/grid/bezierflow/scripts', f'{R}/protocol_audit/scripts', f'{R}/adm_eval/scripts'):
    sys.path.insert(0, p)

import numpy as np
import torch
import tyro

import sit_fc as fc
from audit_common import inception_feats
from sit_common import decode, load_vae, make_pairs


@dataclass
class Args:
    arm: str = 'ctl_bezgrid_sit_N4'
    shard: int = 0
    batch: int = 125


def main(args: Args):
    noise, y = make_pairs(20, 50000, balanced=True)
    sl = slice(10000 * args.shard, 10000 * (args.shard + 1))
    noise, y = noise[sl], y[sl]
    net = fc.load_model()
    p = json.load(open(f'{R}/controlled/controls/{args.arm[4:]}.json'))
    z = torch.cat([fc.affine_rollout(net, noise[i:i + args.batch].to(fc.DEV), y[i:i + args.batch].to(fc.DEV), p).cpu() for i in range(0, len(noise), args.batch)])
    imgs = decode(load_vae(), z)
    pool, logits = inception_feats(imgs)
    tag = f'{args.arm}_cfg1.375ch4_shard{args.shard}'
    np.savez(f'{R}/bench/feats/{tag}.npz', pool=pool, logits=logits)
    from adm_common import adm_activations, make_evaluator  # TF only when scoring
    adm_pool, adm_spatial, adm_probs = adm_activations(make_evaluator(), imgs.permute(0, 2, 3, 1).numpy())
    np.savez(f'{R}/bench/feats_adm/{tag}.npz', pool=adm_pool, spatial=adm_spatial, probs=adm_probs)
    print('done', tag, flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
