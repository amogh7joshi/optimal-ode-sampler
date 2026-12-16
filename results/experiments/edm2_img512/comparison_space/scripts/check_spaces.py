"""One-off smoke: every space gives unit-norm features and a non-zero latent gradient; builds the bank files (run once, serially)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import oc_edm2 as oc  # noqa: E402
import spaces as sp  # noqa: E402

ctx = oc.load_ctx('cuda')
z0 = torch.load(f'{oc.REFS}/val.pt')['ref'][:4].cuda()
for s in sp.SPACES[1:]:
    sf = sp.SpaceFeat(ctx, s)
    z = z0.clone().requires_grad_(True)
    f = sf(z, grad=True)
    (f[0] - f[1]).pow(2).sum().backward()
    print(s, tuple(f.shape), 'norm', float(f.norm(dim=1).mean()), 'grad', float(z.grad.abs().mean()), 'bank', tuple(sf.bank.shape), flush=True)
    assert z.grad.abs().sum() > 0, s
