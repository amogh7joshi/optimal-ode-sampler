"""ImageNet-256 train DINOv2-L/14 reference stats (all 1.28M train images, ADM center crop to 256). CLI: shard --shard i --nshards K | merge --nshards K."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dino_common import Accumulator, merge

TRAIN = Path('/scratch/gpfs/FHEIDE/data_original/imagenet/train')
OUT = Path('/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/final_ours/sit/refs_dino')


def center_crop_arr(pil_image, image_size=256):
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    cy, cx = (arr.shape[0] - image_size) // 2, (arr.shape[1] - image_size) // 2
    return arr[cy:cy + image_size, cx:cx + image_size]


class Files(torch.utils.data.Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(self.files[i]) as im:
            return torch.from_numpy(center_crop_arr(im.convert('RGB'))).permute(2, 0, 1)


def run_shard(shard, nshards):
    files = sorted(str(p) for d in sorted(TRAIN.iterdir()) for p in d.iterdir())
    n = len(files)
    files = files[n * shard // nshards:n * (shard + 1) // nshards]
    print(f'total {n} shard {shard}/{nshards} files {len(files)}', flush=True)
    acc = Accumulator()
    loader = torch.utils.data.DataLoader(Files(files), batch_size=250, num_workers=8)
    for i, x in enumerate(loader):
        acc.update(x)
        if i % 50 == 0:
            print(i * 250, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    acc.save(OUT / f'shard{shard}of{nshards}.npz')
    print('done', acc.n, flush=True)


def run_merge(nshards):
    s = merge([OUT / f'shard{i}of{nshards}.npz' for i in range(nshards)])
    np.savez(OUT / 'imagenet256_train_dinov2_L14.npz', **s)
    print('merged', s['n'], flush=True)


if __name__ == '__main__':
    pa = argparse.ArgumentParser()
    pa.add_argument('cmd', choices=['shard', 'merge'])
    pa.add_argument('--shard', type=int, default=0)
    pa.add_argument('--nshards', type=int, default=16)
    a = pa.parse_args()
    run_shard(a.shard, a.nshards) if a.cmd == 'shard' else run_merge(a.nshards)
