"""One 10k shard of the 50k balanced FID set (noise seed 20), sampled with UniPC-3 at 20 steps; saves Inception pool + logit features."""
from dataclasses import dataclass

import numpy as np
import tyro

from audit_common import OUT, inception_feats
from sit_common import decode, load_model, load_vae, make_pairs
from sota_common import sample_sota


@dataclass
class Args:
    shard: int = 0
    method: str = 'unipc3'
    n: int = 20


def main(args: Args):
    noise, y = make_pairs(20, 50000, balanced=True)
    sl = slice(10000 * args.shard, 10000 * (args.shard + 1))
    z = sample_sota(load_model(), noise[sl], y[sl], args.method, args.n, 125)
    pool, logits = inception_feats(decode(load_vae(), z))
    np.savez(f'{OUT}/feats/{args.method}_N{args.n}_shard{args.shard}.npz', pool=pool, logits=logits)
    print('done', args.shard, pool.shape, flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
