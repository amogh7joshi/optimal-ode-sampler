"""Section L smoothness screen: regularity.py smooth_part with phi swapped; one model per call, all candidate nets."""
import json
import os
import sys
import time

R = '.'
sys.path.insert(0, f'{R}/consolidated/regularity/scripts')
sys.path.insert(0, f'{R}/consolidated/regularity_fnet/scripts')

import regularity as rg
import torch

import fnet

OUT = f'{R}/consolidated/regularity_fnet/out'


def main():
    model = sys.argv[sys.argv.index('--model') + 1]
    chunk_s = int(sys.argv[sys.argv.index('--chunk-s') + 1])
    rg.seed_all(0)
    m = rg.Model(model, 'mmd', 4)
    names = [n for n in fnet.NAMES if not (n == 'ssl_r18_32' and model != 'results/experiments/cifar10')]
    os.makedirs(OUT, exist_ok=True)
    for name in names:
        phi = fnet.build(name)
        m.feat = lambda z, grad, phi=phi: phi(z)
        t0 = time.time()
        res = rg.smooth_part(m, 256, 16, [0.01, 0.03, 0.1], chunk_s)
        res.update(model=model, fnet=name)
        json.dump(res, open(f'{OUT}/smooth_{model}_{name}.json', 'w'), indent=1)
        print(name, f'{time.time() - t0:.0f}s', json.dumps({k: v for k, v in res.items() if k.startswith('nonlin')}), flush=True)
        del phi
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
