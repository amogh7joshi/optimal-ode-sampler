"""Design the N=5 shared schedule with cost MSE/MSE_0 + lambda MMD2(DINOv2 feats of decoded images, exact-solver bank)/MMD2_0, init at the lambda=0 optimum."""
import json
import time
from dataclasses import dataclass

import numpy as np
import torch
import tyro

from dist_common import OUT, bank_feats, dino_feats, feats_grad, feats_nograd, load_dino, mmd2
from design_eval import rollout_grad
from sit_common import DEV, ROOT, load_model, load_vae, multistep


@dataclass
class Args:
    lam: float = 1.0
    mb: int = 32
    lr_h: float = 0.05
    lr_c: float = 0.02
    budget_s: float = 900.0
    max_iters: int = 100000
    smoke: bool = False


@torch.no_grad()
def val_terms(net, vae, dino, bank, noise, y, ref, w, c_free):
    h = torch.softmax(w, 0)
    c = torch.cat([torch.zeros(1, device=DEV), c_free])
    z = multistep(net, noise, y, h, c)
    return (z - ref).pow(2).mean().item(), mmd2(feats_nograd(vae, dino, z), bank).item()


def main(args: Args):
    d = torch.load(f'{ROOT}/refs.pt')['design']
    noise, y, ref = d['noise'].to(DEV), d['y'].to(DEV), d['ref'].to(DEV)
    net, vae, dino = load_model(), load_vae(), load_dino()
    bank = bank_feats(dino)
    ctrl = json.load(open(f'{ROOT}/controls.json'))['optimal_N5']
    w = torch.tensor(np.log(ctrl['h']), dtype=torch.float32, device=DEV).requires_grad_(True)
    c_free = torch.tensor(ctrl['c'][1:], dtype=torch.float32, device=DEV).requires_grad_(True)
    opt = torch.optim.Adam([{'params': [w], 'lr': args.lr_h}, {'params': [c_free], 'lr': args.lr_c}])
    val = slice(len(noise) - 128, len(noise))
    tr = len(noise) - 128
    mse0, mmd0 = val_terms(net, vae, dino, bank, noise[val], y[val], ref[val], w.detach(), c_free.detach())
    mmd0 = max(abs(mmd0), 1e-6)
    print(f'init val mse {mse0:.5f} mmd2 {mmd0:.6f}', flush=True)
    best = (mse0 / mse0 + args.lam * (mmd0 / mmd0), w.detach().clone(), c_free.detach().clone())
    gen = torch.Generator().manual_seed(123)
    log = []
    t0 = time.time()
    for it in range(args.max_iters):
        idx = torch.randperm(tr, generator=gen)[:args.mb].to(DEV)
        opt.zero_grad(set_to_none=True)
        z = rollout_grad(net, noise[idx], y[idx], w, c_free)
        j = (z - ref[idx]).pow(2).mean() / mse0 + args.lam * mmd2(feats_grad(vae, dino, z), bank) / mmd0
        j.backward()
        opt.step()
        if args.smoke:
            torch.cuda.synchronize()
            print(f'step {it} {time.time() - t0:.1f}s peak_mem_gb {torch.cuda.max_memory_allocated() / 2**30:.1f} J {j.item():.4f}', flush=True)
            if it == 2:
                return
            continue
        done = time.time() - t0 > args.budget_s
        if (it + 1) % 10 == 0 or done:
            m, g = val_terms(net, vae, dino, bank, noise[val], y[val], ref[val], w.detach(), c_free.detach())
            jv = m / mse0 + args.lam * g / mmd0
            log.append((it + 1, j.item(), m, g, jv))
            print(f'it={it + 1} J_mb={j.item():.4f} val_mse={m:.5f} val_mmd2={g:.6f} val_J={jv:.4f} {time.time() - t0:.0f}s', flush=True)
            if jv < best[0]:
                best = (jv, w.detach().clone(), c_free.detach().clone())
        if done:
            break
    h = torch.softmax(best[1], 0).cpu().numpy().astype(np.float64)
    c = np.concatenate([[0.0], best[2].cpu().numpy()]).astype(np.float64)
    json.dump(dict(h=h.tolist(), c=c.tolist(), val_J=best[0], mse0=mse0, mmd0=mmd0, iters=it + 1, log=log), open(f'{OUT}/controls/lam{args.lam:g}.json', 'w'))
    print('done', h, c, flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
