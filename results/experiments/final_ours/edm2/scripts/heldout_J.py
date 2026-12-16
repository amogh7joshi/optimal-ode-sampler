"""Held-out J of the FINAL EDM2 controls (B N3-6, A' N5; ema + final; seeds 123-125) on refs_ours/test.pt noises, each cell with its own objective (A'/A: mmd CLS, B: mmd_patch)."""
import json
import sys
from pathlib import Path

import torch

OC = Path(__file__).resolve().parents[2].parent
sys.path.insert(0, str(OC / 'edm2_img512' / 'structure' / 'scripts'))
import structure as st  # noqa: E402

CTL = OC / 'final_ours' / 'edm2' / 'controls'
CELLS = [(f'finB_N{n}', n) for n in (3, 4, 5, 6)] + [('finAs_N5', 5)]


class Fixed:
    def __init__(self, a, B, tau):
        self.a, self.B, self.tau = a, B, tau

    def rollout(self, ctx, noise, labels):
        return st.tab_rollout(ctx['net'], ctx['gnet'], ctx['w'], noise, labels, self.a, self.B, self.tau)


def main():
    ctx = st.oc.load_ctx(st.DEV)
    test = st.de.load_split(ctx, str(st.oc.REFS), 'test')
    banks = {'mmd': torch.load(st.oc.REFS / 'bank.pt')['feats'].to(st.DEV), 'mmd_patch': st.de.patch_bank(ctx, str(st.oc.REFS))}
    out = {}
    for prefix, n in CELLS:
        for s in (123, 124, 125):
            for v in ('ema', 'final'):
                nm = f'{prefix}_s{s}_{v}'
                p = json.load(open(CTL / f'{nm}.json'))
                a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device=st.DEV) for k in ('a', 'B', 'tau'))
                obj = p['objective']
                J = st.evaluate(ctx, Fixed(a, B, tau), test, banks[obj], [], patch=obj == 'mmd_patch')['mmd']
                out[f'{p["method"]}_50k'] = dict(heldout_J=J, objective=obj, n=n, seed=s, variant=v, n_test=len(test[0]))
                print(nm, obj, J, flush=True)
    json.dump(out, open(OC / 'final_ours' / 'edm2' / 'heldout_J.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
