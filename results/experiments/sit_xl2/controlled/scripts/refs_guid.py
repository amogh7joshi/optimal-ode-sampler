"""Guidance-specific dopri5 (tol 1e-5) refs; SIT_GUIDANCE selects the field. --part calib (seed 30 x1000) | val (seed 31 x256) | test (seed 1 x1000) | bank (2000 balanced seed-2 teacher images -> DINOv2 feats)."""
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, 'sit_xl2/scripts')
sys.path.insert(0, 'sit_xl2/distribution/scripts')

import torch
import tyro

from dist_common import N_BANK, DEV, dino_feats, load_dino
from sit_common import GUIDANCE, ROOT, decode, guided_path, load_model, load_vae, make_pairs, reference

SETS = dict(calib=(30, 1000, f'{ROOT}/controlled/refs_calib.pt'), val=(31, 256, f'{ROOT}/controlled/refs_val.pt'), test=(1, 1000, f'{ROOT}/refs_test.pt'))


@dataclass
class Args:
    part: str = 'calib'
    batch: int = 128
    seed_offset: int = 0


def main(args: Args):
    assert GUIDANCE != 'g15c3', 'g15c3 files already exist'
    net = load_model()
    t0 = time.time()
    if args.part == 'bank':
        noise, y = make_pairs(2, 10000, balanced=True)
        z, nfe = reference(net, noise[:N_BANK], y[:N_BANK], 1e-5, args.batch)
        imgs = decode(load_vae(), z)
        dino = load_dino()
        feats = torch.cat([dino_feats(dino, imgs[i:i + 100].to(DEV).float() / 255) for i in range(0, N_BANK, 100)]).cpu()
        torch.save(feats, guided_path(f'{ROOT}/distribution/bank.pt'))
    else:
        seed, n, path = SETS[args.part]
        if args.seed_offset:
            seed, path = seed + args.seed_offset, path.replace('.pt', f'_off{args.seed_offset}.pt')
        noise, y = make_pairs(seed, n)
        ref, nfe = reference(net, noise, y, 1e-5, args.batch)
        key = 'calib' if args.part == 'calib' else args.part
        torch.save({key: dict(noise=noise, y=y, ref=ref, nfe=nfe), 'tol': 1e-5}, guided_path(path))
    print('done', GUIDANCE, args.part, 'nfe', nfe, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
