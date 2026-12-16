"""Extra calibration data: --mode seed: 1000 calibration noises for another seed (terminal refs); --mode traj: dopri5 trajectories on a 101-point t grid for the seed-30 calibration and seed-31 validation sets (DSS-style trajectory supervision)."""
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, 'sit_xl2/scripts')
sys.path.insert(0, 'cifar10/vendor')

import torch
import tyro
from torchdiffeq import odeint

from sit_common import DEV, ROOT, load_model, make_pairs, reference, velocity

OUT = f'{ROOT}/controlled'


@dataclass
class Args:
    mode: str = 'seed'
    seed: int = 32
    batch: int = 128


@torch.no_grad()
def trajectories(net, noise, y, batch):
    grid = torch.linspace(0.0, 1.0, 101, device=DEV)
    out = []
    for i in range(0, len(noise), batch):
        x, yy = noise[i:i + batch].to(DEV), y[i:i + batch].to(DEV)
        traj = odeint(lambda t, s: velocity(net, s, t, yy), x, grid, rtol=1e-5, atol=1e-5, method='dopri5')
        out.append(traj.transpose(0, 1).half().cpu())
    return torch.cat(out)


def main(args: Args):
    net = load_model()
    t0 = time.time()
    if args.mode == 'seed':
        noise, y = make_pairs(args.seed, 1000)
        ref, nfe = reference(net, noise, y, 1e-5, args.batch)
        torch.save(dict(calib=dict(noise=noise, y=y, ref=ref, nfe=nfe)), f'{OUT}/refs_calib_seed{args.seed}.pt')
    else:
        d = torch.load(f'{OUT}/refs_calib.pt')
        out = {k: trajectories(net, d[k]['noise'], d[k]['y'], args.batch) for k in ('calib', 'val')}
        torch.save(out, f'{OUT}/refs_traj.pt')
    print('done', args.mode, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
