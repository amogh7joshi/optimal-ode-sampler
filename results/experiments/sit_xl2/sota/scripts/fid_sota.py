"""FID-10k of one SOTA solver at one N, same 10k balanced pairs (noise seed 2) and ADM reference as fid_job.py."""
import json
import time
from dataclasses import dataclass

import tyro

from sota_common import OUT, sample_sota
from sit_common import decode, fid_of, load_model, load_vae, make_pairs


@dataclass
class Args:
    method: str = 'dpmpp2m'
    n: int = 5
    batch: int = 125


def main(args: Args):
    noise, y = make_pairs(2, 10000, balanced=True)
    net, vae = load_model(), load_vae()
    t0 = time.time()
    z = sample_sota(net, noise, y, args.method, args.n, args.batch)
    sample_s = time.time() - t0
    fid = fid_of(decode(vae, z))
    print(f'{args.method} N={args.n} fid10k {fid:.3f} sample_s {sample_s:.0f}', flush=True)
    json.dump(dict(fid=fid, sample_s=sample_s), open(f'{OUT}/results/fid_{args.method}_N{args.n}.json', 'w'))


if __name__ == '__main__':
    main(tyro.cli(Args))
