"""Section L rank agreement: regenerate 5k samples per classical arm (cifar / ffhq), score MMD2 vs the bank in each candidate feature space."""
import argparse
import json
import sys
import time
from pathlib import Path

R = '.'
sys.path.insert(0, f'{R}/consolidated/rank_agreement/scripts')
sys.path.insert(0, f'{R}/consolidated/regularity_fnet/scripts')

import ra_run as ra
import torch

import fnet

O = Path(f'{R}/consolidated/regularity_fnet')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=['cifar', 'ffhq'])
    p.add_argument('--part', type=int, default=0)
    p.add_argument('--nparts', type=int, default=1)
    p.add_argument('--n', type=int, default=5000)
    a = p.parse_args()
    runner = ra.EdmPixel(a.model, a.n)
    refs = f'{R}/edm_ffhq_afhq/refs/ffhq' if a.model == 'ffhq' else f'{R}/edm_cifar/refs'
    ref = torch.load(f'{refs}/bank.pt')['ref'].to(ra.DEV)
    names = [n for n in fnet.NAMES if not (n == 'ssl_r18_32' and a.model != 'cifar')]
    phis = {n: fnet.build(n) for n in names}
    banks = {n: fnet.feats_nograd(phis[n], ref) for n in names}
    items = ra.lpt_split(json.load(open(f'{R}/consolidated/rank_agreement/manifest.json'))[a.model], a.nparts, a.part)
    path = O / 'results' / f'{a.model}_part{a.part}of{a.nparts}.jsonl'
    path.parent.mkdir(exist_ok=True)
    done = {json.loads(l)['arm'] for l in open(path)} if path.exists() else set()
    for it in items:
        if it['arm'] in done:
            continue
        t0 = time.time()
        parts = it['arm'].split(':')
        fn = runner.ec.diff_sampler(parts[0], int(parts[1]), len(parts) > 2)
        imgs = runner.ec.gen(fn, runner.net, list(range(a.n)), runner.batch)
        x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().to(ra.DEV) / 127.5 - 1
        row = dict(it, model=a.model, n_samples=a.n, bank_n=len(ref), mmd2={n: ra.mmd2_f64(fnet.feats_nograd(phis[n], x), banks[n]) for n in names}, wall_s=time.time() - t0)
        print(json.dumps(row), flush=True)
        with open(path, 'a') as f:
            f.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
