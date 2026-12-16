"""Terminal MSE to the dopri5 reference on the 1000 held-out test noises (SIT_GUIDANCE=g1375c4) for every principal SiT arm at one NFE; writes consolidated/fidelity_parts/sit_N<n>.json."""
import glob
import json
import os
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, 'results/experiments/sit_xl2/scripts')
sys.path.insert(0, 'results/experiments/sit_xl2/bench/scripts')

import torch
import tyro

from gen_arm import arm_spec, multistep, run_solver
from sit_common import DEV, GUIDANCE, ROOT, guided_path, load_model

OUT = 'consolidated/fidelity_parts'


@dataclass
class Args:
    n: int = 3
    batch: int = 125


def main(args: Args):
    assert GUIDANCE == 'g1375c4', GUIDANCE
    net = load_model()
    test = torch.load(guided_path(f'{ROOT}/refs_test.pt'))['test']
    noise, y, ref = test['noise'], test['y'], test['ref'].float()
    n = args.n
    arms = [f'euler_N{n}', f'ab2_N{n}', f'ab3_N{n}', f'ipndm_N{n}', f'dpmpp2m_N{n}', f'dpmpp2m_lsnr_N{n}', f'unipc3_N{n}']
    if n % 2 == 0:
        arms.append(f'heun_N{n}')
    if 5 <= n <= 10:
        arms.append(f'dss{n}')
    arms += sorted('ctl_' + os.path.basename(p)[:-5] for p in glob.glob(f'{ROOT}/controlled/controls/g1375c4_*_N{n}.json'))
    res = {}
    for arm in arms:
        t0 = time.time()
        try:
            spec = arm_spec(arm)
            if isinstance(spec[0], str):
                run = lambda x, yy: run_solver(net, x, yy, spec[0], spec[1], 1.375, True)
            else:
                run = lambda x, yy: multistep(net, x, yy, *spec, 1.375, True)
            z = torch.cat([run(noise[i:i + args.batch].to(DEV), y[i:i + args.batch].to(DEV)).float().cpu() for i in range(0, len(noise), args.batch)])
            res[arm] = dict(nfe=n, mse=float((z - ref).pow(2).mean()), n_test=len(noise))
        except Exception as e:
            res[arm] = dict(nfe=n, error=repr(e))
        print(arm, res[arm], f'{time.time() - t0:.0f}s', flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f'{OUT}/sit_N{n}.json', 'w'), indent=1)


if __name__ == '__main__':
    main(tyro.cli(Args))
