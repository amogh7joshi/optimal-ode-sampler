"""UniPC-3 run on the optimal-control time grids (fidelity N=5/10, distribution lambda 10 N=5); held-out MSE and FID-10k."""
import json
import sys

sys.path.insert(0, 'sit_xl2/scripts')

import numpy as np
import torch
from diffusers import UniPCMultistepScheduler

from sit_common import DEV, ROOT, decode, fid_of, load_model, load_vae, make_pairs, velocity

OUT = f'{ROOT}/unipc_ocgrid'


def grids():
    fid = json.load(open(f'{ROOT}/summary.json'))['results']
    dist = json.load(open(f'{ROOT}/distribution/summary.json'))
    return {
        'uniform_N5': [0.2] * 5,
        'fidelity_N5': fid['optimal_N5']['h'],
        'fidelity_N10': fid['optimal_N10']['h'],
        'lambda10_N5': dist['lambda 10']['h'],
    }


@torch.no_grad()
def solve(net, x, y, h):
    t = np.concatenate([[0.0], np.cumsum(h)[:-1]])
    sched = UniPCMultistepScheduler(use_flow_sigmas=True, flow_shift=1.0, prediction_type='flow_prediction', solver_order=3,
                                    final_sigmas_type='zero', lower_order_final=True)
    sched.set_timesteps(device=DEV, sigmas=1.0 - t)
    for i, ts in enumerate(sched.timesteps):
        x = sched.step(-velocity(net, x, 1.0 - float(sched.sigmas[i]), y), ts, x).prev_sample
    return x


def sample(net, noise, y, h, batch=125):
    return torch.cat([solve(net, noise[i:i + batch].to(DEV), y[i:i + batch].to(DEV), h).cpu() for i in range(0, len(noise), batch)])


def main():
    net, vae = load_model(), load_vae()
    test = torch.load(f'{ROOT}/refs.pt')['test']
    fid_noise, fid_y = make_pairs(2, 10000, balanced=True)
    res = {}
    for name, h in grids().items():
        out = sample(net, test['noise'], test['y'], h)
        r = dict(h=[float(v) for v in h], mse=float((out - test['ref']).pow(2).flatten(1).mean(1).mean()))
        if name != 'uniform_N5':
            r['fid'] = fid_of(decode(vae, sample(net, fid_noise, fid_y, h)))
        res[name] = r
        print(name, {k: v for k, v in r.items() if k != 'h'}, flush=True)
        json.dump(res, open(f'{OUT}/summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
