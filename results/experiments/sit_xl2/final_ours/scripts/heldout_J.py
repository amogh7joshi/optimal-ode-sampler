"""Held-out J of the FINAL flow controls (winner A; N3,4,5,6,8; seeds 123-125; ema + final) on the 1000 test noises, cost A as in final_flow.design. CLI: --model sit|fdcn."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_flow as ff  # noqa: E402


def load_test(model):
    if model == 'sit':
        return torch.load(ff.sc.guided_path(f'{ff.sc.ROOT}/refs_test.pt'), weights_only=False)['test']
    return torch.load(f'{ff.fc.F}/controlled/refs_test.pt', weights_only=False)['test']


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--model', choices=['sit', 'fdcn'], required=True)
    pa.add_argument('--cand', choices=['A', 'B'], default='A')
    pa.add_argument('--tag', default='')
    pa.add_argument('--ns', default='3,4,5,6,8')
    pa.add_argument('--variants', default='ema,final')
    args = pa.parse_args()
    model, cand = args.model, args.cand
    net, vel = ff.load_net(model)
    vae, dino = ff.sc.load_vae(), ff.load_dino()
    bank = ff.load_bank(model, cand)
    test = load_test(model)
    noise, y = test['noise'].to(ff.DEV), test['y'].to(ff.DEV)
    path = ff.OUT[model] / f'heldout_J{args.tag}.json'
    out = json.load(open(path)) if path.exists() else {}
    for n in [int(x) for x in args.ns.split(',')]:
        for s in ff.SEEDS:
            for v in args.variants.split(','):
                ctl = f'{cand}{args.tag}_N{n}_s{s}_{v}'
                p = json.load(open(ff.OUT[model] / 'controls' / f'{ctl}.json'))
                a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device=ff.DEV) for k in ('a', 'B', 'tau'))
                with torch.no_grad():
                    z = torch.cat([ff.tab_rollout(vel, net, noise[i:i + 125], y[i:i + 125], a, B, tau) for i in range(0, len(noise), 125)])
                    J = float(ff.mmd2(ff.feats(cand, vae, dino, z, False), bank))
                out[ctl] = dict(heldout_J=J, objective=cand, n=n, seed=s, variant=v, n_test=len(noise))
                print(ctl, J, flush=True)
    json.dump(out, open(path, 'w'), indent=1)


if __name__ == '__main__':
    main()
