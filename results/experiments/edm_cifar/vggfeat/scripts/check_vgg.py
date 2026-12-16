"""One-off finiteness check of the VGG16 MMD objective loss and gradient on CPU at 32 and 64 px."""
import sys

import torch

sys.path.insert(0, "edm_cifar/scripts")
import design_edm as de  # noqa: E402

net = de.VGGFeat()
for res in (32, 64):
    x = (torch.rand(8, 3, res, res) * 2 - 1).requires_grad_(True)
    b = de.feats_nograd(net, torch.rand(16, 3, res, res) * 2 - 1)
    loss = de.mmd2(de.dino_feats(net, x), b)
    loss.backward()
    print(res, float(loss), bool(torch.isfinite(loss)), bool(torch.isfinite(x.grad).all()), float(x.grad.abs().max()), b.dtype)
