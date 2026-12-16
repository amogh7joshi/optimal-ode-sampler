"""Port-style teacher for CIFAR-10: EDM Heun-64 (127 NFE, rho 7, sigma_N=0) on seeds 5000000+, same as gas_edm2.make_refs (noise = per-seed randn, image = teacher output in [-1,1])."""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import edm_common as ec  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / 'data'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=1400)
    p.add_argument('--seed0', type=int, default=5000000)
    p.add_argument('--steps', type=int, default=64)
    a = p.parse_args()
    out = OUT / f'teacher_heun{a.steps}_n{a.n}.pt'
    if out.exists():
        print(f'{out} exists', flush=True)
        return
    net = ec.load_net()
    seeds = list(range(a.seed0, a.seed0 + a.n))
    noise, imgs = [], []
    for i in range(0, a.n, 200):
        rnd = ec.StackedRandomGenerator('cuda', seeds[i:i + 200])
        z = rnd.randn([len(seeds[i:i + 200]), 3, 32, 32], device='cuda')
        with torch.no_grad():
            noise.append(z.cpu())
            imgs.append(ec.edm_heun(net, z.clone(), a.steps).float().cpu())
        print(f'teacher {i + len(z)}/{a.n}', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(seeds=seeds, noise=torch.cat(noise), images=torch.cat(imgs), teacher=f'EDM Heun {a.steps} steps ({2 * a.steps - 1} NFE), rho 7, sigma_N=0'), str(out) + '.tmp')
    out.with_suffix('.pt.tmp').rename(out)


if __name__ == '__main__':
    main()
