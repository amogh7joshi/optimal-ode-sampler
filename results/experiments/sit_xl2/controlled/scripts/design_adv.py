"""GAS-style adversarial terminal cost on the Adams-form solver (same pipeline as design2.py): relativistic GAN loss (R3GAN form, softplus of the
critic difference) with R1 + R2 gradient penalties; the critic is a small conv net on 4x32x32 latents trained from scratch, comparing the solver's
outputs with exact-solver latents of independent calibration noises (no real images). Objectives: mse_adv = MSE/MSE0 + lam * adversarial, adv = adversarial only.
Not GAS itself (different solver family, critic architecture and model); final controls are the EMA of the iterates, as in GAS."""
import json
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, 'sit_xl2/scripts')
sys.path.insert(0, 'sit_xl2/distribution/scripts')
sys.path.insert(0, 'sit_xl2/controlled/scripts')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro

from design import mask, rollout
from design2 import init_params, real_bank
from dist_common import bank_feats, feats_nograd, load_dino, mmd2
from sit_common import DEV, ROOT, load_model, load_vae

OUT = f'{ROOT}/controlled'


@dataclass
class Args:
    name: str = 'test'
    family: str = 'ours3'
    n: int = 5
    init: str = 'euler'
    objective: str = 'mse_adv'
    lam: float = 1.0
    gamma: float = 1.0
    lr_d: float = 2e-4
    ema: float = 0.99
    seed: int = 123
    mb: int = 32
    lr_h: float = 0.05
    lr_c: float = 0.02
    budget_s: float = 1200.0
    batch: int = 128


class Critic(nn.Module):
    """Small conv critic on SD-VAE latents (4x32x32 -> scalar)."""

    def __init__(self, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, ch, 3, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(ch, 2 * ch, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(2 * ch, 4 * ch, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(4 * ch, 4 * ch, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Flatten(), nn.Linear(4 * ch * 16, 1))

    def forward(self, z):
        return self.net(z).squeeze(1)


def critic_loss(D, fake, real, gamma):
    """Relativistic loss softplus(D(fake) - D(real)) with R1 (real) and R2 (fake) gradient penalties."""
    fake, real = fake.detach().requires_grad_(True), real.detach().requires_grad_(True)
    df, dr = D(fake), D(real)
    loss = F.softplus(df - dr).mean()
    gr, gf = torch.autograd.grad((dr.sum(), df.sum()), (real, fake), create_graph=True)
    return loss + 0.5 * gamma * (gr.pow(2).flatten(1).sum(1).mean() + gf.pow(2).flatten(1).sum(1).mean())


def main(args: Args):
    torch.manual_seed(args.seed)
    net = load_model()
    cal = torch.load(f'{OUT}/refs_calib.pt')['calib']
    M = mask(args.family, args.n)
    w0, C0 = init_params(args)
    w = torch.tensor(w0, dtype=torch.float32, device=DEV).requires_grad_(True)
    Cf = torch.tensor(C0, dtype=torch.float32, device=DEV).requires_grad_(True)
    opt = torch.optim.Adam([{'params': [w], 'lr': args.lr_h}, {'params': [Cf], 'lr': args.lr_c}])
    D = Critic().to(DEV)
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr_d, betas=(0.0, 0.99))
    noise, y, ref = cal['noise'].to(DEV), cal['y'].to(DEV), cal['ref'].to(DEV)
    ema_w, ema_C = w.detach().clone(), (Cf * M).detach().clone()
    gen = torch.Generator().manual_seed(args.seed)
    mse0 = None
    t0, it, log = time.time(), 0, []
    while True:
        idx = torch.randperm(len(noise), generator=gen)[:args.mb].to(DEV)
        ridx = torch.randperm(len(noise), generator=gen)[:args.mb].to(DEV)
        z = rollout(net, noise[idx], y[idx], w, Cf * M, True)
        opt_d.zero_grad(set_to_none=True)
        ld = critic_loss(D, z, ref[ridx], args.gamma)
        ld.backward()
        opt_d.step()
        opt.zero_grad(set_to_none=True)
        adv = F.softplus(D(ref[ridx]) - D(z)).mean()
        mse = (z - ref[idx]).pow(2).mean()
        if mse0 is None:
            mse0 = max(float(mse), 1e-8)
        loss = adv if args.objective == 'adv' else mse / mse0 + args.lam * adv
        loss.backward()
        opt.step()
        with torch.no_grad():
            ema_w.mul_(args.ema).add_(w.detach(), alpha=1 - args.ema)
            ema_C.mul_(args.ema).add_((Cf * M).detach(), alpha=1 - args.ema)
        it += 1
        done = time.time() - t0 > args.budget_s
        if it % 10 == 0 or done:
            log.append((it, float(loss), float(mse), float(adv), float(ld)))
            print(f'{args.name} it={it} loss={float(loss):.4f} mse={float(mse):.5f} adv={float(adv):.4f} critic={float(ld):.4f} {time.time() - t0:.0f}s', flush=True)
        if done:
            break
    test = torch.load(f'{ROOT}/refs.pt')['test']
    z = torch.cat([rollout(net, test['noise'][i:i + args.batch].to(DEV), test['y'][i:i + args.batch].to(DEV), ema_w, ema_C, False).detach().cpu()
                   for i in range(0, len(test['noise']), args.batch)])
    vae, dino = load_vae(), load_dino()
    with torch.no_grad():
        f = feats_nograd(vae, dino, z.to(DEV))
        test_mmd = dict(teacher=float(mmd2(f, bank_feats(dino))), real=float(mmd2(f, real_bank(dino))))
    res = dict(name=args.name, family=args.family, n=args.n, init=args.init, objective=args.objective, lam=args.lam, gamma=args.gamma,
               seed=args.seed, budget_s=args.budget_s, iters=it, n_params=int(args.n + M.sum().item()), calib_noises=len(noise),
               dt=torch.softmax(ema_w, 0).tolist(), C=ema_C.tolist(), test_mse=float((z - test['ref']).pow(2).mean()), test_mmd=test_mmd, log=log)
    json.dump(res, open(f'{OUT}/controls/{args.name}.json', 'w'), indent=1)
    print(args.name, 'test_mse', round(res['test_mse'], 5), 'test_mmd', test_mmd, 'dt', np.round(res['dt'], 3), flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
