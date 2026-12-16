"""FID-10k of one sampler at one N (or a shard of the dopri5 reference), classes balanced, noise seed 2, vs the ADM ImageNet-256 batch."""
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import tyro

from sit_common import ROOT, decode, fid_of, load_model, load_vae, make_pairs, reference, sample, uniform_controls

N_FID = 10000


@dataclass
class Args:
    sampler: str = 'euler'
    n: int = 5
    ref_shard: int = -1
    n_shards: int = 4
    batch: int = 125


def main(args: Args):
    os.makedirs(f'{ROOT}/fid', exist_ok=True)
    noise, y = make_pairs(2, N_FID, balanced=True)
    net = load_model()
    vae = load_vae()
    t0 = time.time()
    if args.ref_shard >= 0:
        per = N_FID // args.n_shards
        sl = slice(args.ref_shard * per, (args.ref_shard + 1) * per)
        z, nfe = reference(net, noise[sl], y[sl], 1e-5, args.batch)
        np.save(f'{ROOT}/fid/ref_shard{args.ref_shard}.npy', decode(vae, z).numpy())
        print(f'shard {args.ref_shard} done {time.time() - t0:.0f}s nfe {nfe}', flush=True)
        return
    if args.sampler == 'optimal':
        ctrl = json.load(open(f'{ROOT}/controls.json'))[f'optimal_N{args.n}']
        h, c = np.array(ctrl['h']), np.array(ctrl['c'])
    else:
        h, c = uniform_controls(args.n, 0.5 if args.sampler == 'ab2' else 0.0)
    z = sample(net, noise, y, h, c, args.batch)
    sample_s = time.time() - t0
    imgs = decode(vae, z)
    fid = fid_of(imgs)
    print(f'{args.sampler} N={args.n} fid10k {fid:.3f} sample_s {sample_s:.0f}', flush=True)
    with open(f'{ROOT}/fid/{args.sampler}_N{args.n}.json', 'w') as f:
        json.dump(dict(fid=fid, sample_s=sample_s, total_s=time.time() - t0, h=h.tolist(), c=c.tolist()), f)


if __name__ == '__main__':
    main(tyro.cli(Args))
