"""Design the ours3 Adams-form solver on DiT-XL/2 (CFG 1.5): MMD^2 (DINOv2-B CLS of VAE-decoded 256 images) to the DDIM-250 bank, Adam through the checkpointed rollout from the DDIM init.
Wall budget (val included); best-on-val is logged, headline is the LAST ITERATE (--variants writes <name>_final and <name>_ema). Writes ours/controls/<name>.json."""
import json
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, 'dit_xl2/ours/scripts')

import numpy as np
import torch
import tyro
from torch.utils.checkpoint import checkpoint

import oc_dit as oc
from dist_common import dino_feats, load_dino
from dit_common import DEV, load_model, load_vae, make_pairs

BANK = [f'consolidated/rank_agreement/banks/dit_ddim250_half{h}.pt' for h in (0, 1)]


@dataclass
class Args:
    name: str = ''
    n: int = 4
    mb: int = 32
    lr_h: float = 0.05
    lr_c: float = 0.02
    budget_s: float = 1800.0
    val_every_s: float = 120.0
    seed: int = 123
    batch: int = 64
    dchunk: int = 2
    n_calib: int = 1000
    n_val: int = 128
    variants: bool = False
    ema_decay: float = 0.95


def decode_feats(vae, dino, z):
    img = ((vae.decode(z / 0.18215).sample + 1) / 2).clamp(0, 1)
    return dino_feats(dino, img)


def feats(vae, dino, z, grad=False, chunk=2):
    if grad:
        return torch.cat([checkpoint(decode_feats, vae, dino, z[i:i + chunk], use_reentrant=False) for i in range(0, len(z), chunk)])
    with torch.no_grad():
        return torch.cat([decode_feats(vae, dino, z[i:i + 16]) for i in range(0, len(z), 16)])


@torch.no_grad()
def val_mmd(net, vae, dino, bank, split, sig, C, batch):
    noise, y = split
    z = torch.cat([oc.rollout(net, noise[i:i + batch], y[i:i + batch], sig, C) for i in range(0, len(noise), batch)])
    return float(oc.mmd2(feats(vae, dino, z).double(), bank.double()))


def write_variant(res, tag, w, C):
    sig = oc.sigmas_from_w(w)
    v = {k: x for k, x in res.items() if k != 'log'}
    v.update(name=f"{res['name']}_{tag}", variant=tag, dt=torch.softmax(w, 0).tolist(), sigmas=sig.tolist(), C=C.tolist())
    json.dump(v, open(f'{oc.CONTROLS}/{v["name"]}.json', 'w'), indent=1)


def main(args: Args):
    t_start = time.time()
    name = args.name or f'dit_mmdlast_N{args.n}_s{args.seed}'
    torch.manual_seed(args.seed)
    net, vae, dino = load_model(), load_vae(), load_dino()
    bank = torch.cat([torch.load(p) for p in BANK]).to(DEV)
    cal = [t.to(DEV) for t in make_pairs(args.seed - 92, args.n_calib, balanced=True)]
    val = [t.to(DEV) for t in make_pairs(40, args.n_val)]
    M = oc.mask(args.n)
    w0, C0 = oc.init_params(args.n)
    w = torch.tensor(w0, dtype=torch.float32, device=DEV).requires_grad_(True)
    Cf = torch.tensor(C0, dtype=torch.float32, device=DEV).requires_grad_(True)
    opt = torch.optim.Adam([{'params': [w], 'lr': args.lr_h}, {'params': [Cf], 'lr': args.lr_c}])
    v0 = val_mmd(net, vae, dino, bank, val, oc.sigmas_from_w(w.detach()), (Cf * M).detach(), args.batch)
    norm = max(abs(v0), 1e-12)
    best = (v0, 0)
    log = [(0, None, v0)]
    print(f'{name} init val mmd={v0:.6g}', flush=True)
    gen = torch.Generator().manual_seed(args.seed)
    ema, it, t0, t_train, t_last_val = None, 0, time.time(), 0.0, time.time()
    while time.time() - t0 < args.budget_s:
        t1 = time.time()
        idx = torch.randperm(len(cal[0]), generator=gen)[:args.mb].to(DEV)
        opt.zero_grad(set_to_none=True)
        z = oc.rollout(net, cal[0][idx], cal[1][idx], oc.sigmas_from_w(w), Cf * M, grad=True)
        loss = oc.mmd2(feats(vae, dino, z, grad=True, chunk=args.dchunk), bank) / norm
        loss.backward()
        opt.step()
        cur = [w.detach(), (Cf * M).detach()]
        ema = [c.clone() for c in cur] if it == 0 else [args.ema_decay * e + (1 - args.ema_decay) * c for e, c in zip(ema, cur)]
        torch.cuda.synchronize()
        t_train += time.time() - t1
        it += 1
        last = time.time() - t0 >= args.budget_s
        if time.time() - t_last_val >= args.val_every_s or last:
            v = val_mmd(net, vae, dino, bank, val, oc.sigmas_from_w(w.detach()), (Cf * M).detach(), args.batch)
            t_last_val = time.time()
            log.append((it, float(loss), v))
            if v < best[0]:
                best = (v, it)
            print(f'{name} it={it} loss={float(loss):.4f} val mmd={v:.6g} s/iter={t_train / it:.2f} peak_GB={torch.cuda.max_memory_allocated() / 2**30:.1f} {time.time() - t0:.0f}s', flush=True)
    sig = oc.sigmas_from_w(w.detach())
    res = dict(name=name, method=name, family='ours3', n=args.n, init='ddim', objective='mmd', mb=args.mb, lr_h=args.lr_h, lr_c=args.lr_c, seed=args.seed,
               budget_s=args.budget_s, iters=it, best_it=best[1], val_init=v0, val_best=best[0], val_last=log[-1][2], s_per_iter=t_train / max(it, 1), gpu_min=(time.time() - t_start) / 60,
               calib_seed=args.seed - 92, val_seed=40, bank='dit_ddim250_half{0,1}', dt=torch.softmax(w.detach(), 0).tolist(), sigmas=sig.tolist(), C=(Cf * M).detach().tolist(), log=log)
    json.dump(res, open(f'{oc.CONTROLS}/{name}.json', 'w'), indent=1)
    write_variant(res, 'final', w.detach(), (Cf * M).detach())
    write_variant(res, 'ema', ema[0], ema[1])
    print(f'{name} done last {log[-1][2]:.6g} best {best[0]:.6g}@{best[1]} init {v0:.6g} it={it}', flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
