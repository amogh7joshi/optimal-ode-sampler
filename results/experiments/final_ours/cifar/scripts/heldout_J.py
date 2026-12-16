"""Held-out J of the FINAL winner controls (ema, final) on refs/test.pt noises, with the cell's own objective (final_pixel.val_mmd). DS env var as final_pixel."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_pixel as fp  # noqa: E402


def main():
    win = json.load(open(fp.OUT / 'selection.json'))['winner']
    patch = fp.CANDS[win] == 'mmd_patch'
    net = fp.load_net()
    dino = fp.dsn.load_dino('dino')
    noise = torch.load(fp.REFS / 'test.pt')['noise'].to(fp.DEV)
    bank = fp.feats_nograd(dino, torch.load(fp.REFS / 'bank.pt')['ref'].to(fp.DEV), patch)
    out = {}
    for n in fp.NS:
        for s in fp.SEEDS:
            for v in ('ema', 'final'):
                nm = f'{fp.name_of(win, n, s)}_{v}'
                p = json.load(open(fp.CTL / f'{nm}.json'))
                a, B = (torch.tensor(p[k], dtype=torch.float32, device=fp.DEV) for k in ('a', 'B'))
                with torch.no_grad():
                    z = torch.cat([fp.tab_rollout(net, noise[i:i + 256], a, B) for i in range(0, len(noise), 256)])
                    J = float(fp.dsn.mmd2(fp.feats_nograd(dino, z, patch), bank))
                out[f'ours_{nm}_50k'] = dict(heldout_J=J, objective=fp.CANDS[win], cand=win, n=n, seed=s, variant=v, n_test=len(noise))
                print(nm, J, flush=True)
    json.dump(out, open(fp.OUT / 'heldout_J.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
