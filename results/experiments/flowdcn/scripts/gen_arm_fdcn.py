"""gen_arm.py on FlowDCN-XL-2M: same arms (euler_N, heun_N, ab2_N, ab3_N, unipc3_N, dpmpp2m_N, ctl_<name> from F/controlled/controls), same 50k balanced set (noise seed 20), ADM feats per shard.
Guidance is always the official all-channel CFG. ctl arms whose JSON carries a nonzero 'xi' evaluate the network at clamp(t_k + xi_k, 0, 1) on the unchanged grid (default xi = 0: old path). --shard-size < 10000 splits a shard (index counted in units of shard-size) so long gate runs fit the wall limit."""
import json
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, 'flowdcn/scripts')

import numpy as np
import torch
import tyro

import flowdcn_common as fc
import gen_arm as ga
from sit_common import decode, load_vae, make_pairs
from audit_common import inception_feats

F = fc.F


@dataclass
class Args:
    arm: str = 'euler_N10'
    cfg: float = 1.375
    shard: int = 0
    shard_size: int = 10000
    n_total: int = 50000
    batch: int = 125
    adm: bool = False
    dino: bool = False


def guided(net, x, t, y, cfg, all_channels=True):
    return fc.guided_velocity(net, x, t, y, cfg)


ga.guided = guided
ga.ROOT = F


def ctl_xi(arm):
    if not arm.startswith('ctl_'):
        return None
    xi = np.array(json.load(open(f'{F}/controlled/controls/{arm[4:]}.json')).get('xi', []), dtype=np.float64)
    return xi if xi.size and np.any(xi != 0) else None


@torch.no_grad()
def multistep_xi(net, x, y, dt, C, xi, cfg):
    t, vs = 0.0, []
    for i in range(len(dt)):
        vs.append(fc.guided_velocity(net, x, min(max(t + float(xi[i]), 0.0), 1.0), y, cfg))
        w = list(C[i, :i]) + [1.0 - C[i, :i].sum()]
        x = x + float(dt[i]) * sum(float(wj) * vj for wj, vj in zip(w, vs))
        t += float(dt[i])
    return x


def main(args: Args):
    noise, y = make_pairs(20, args.n_total, balanced=True)
    sl = slice(args.shard_size * args.shard, args.shard_size * (args.shard + 1))
    noise, y = noise[sl], y[sl]
    net = fc.load_model()
    affine = None
    if args.arm.startswith('ctl_'):
        pj = json.load(open(f'{F}/controlled/controls/{args.arm[4:]}.json'))
        affine = pj if 'tau' in pj else None
    spec = None if affine else ga.arm_spec(args.arm)
    xi = ctl_xi(args.arm)
    outs = []
    for i in range(0, len(noise), args.batch):
        xb, yb = noise[i:i + args.batch].to(fc.DEV), y[i:i + args.batch].to(fc.DEV)
        if affine is not None:
            outs.append(fc.affine_rollout(net, xb, yb, affine, args.cfg).cpu())
        elif xi is not None:
            outs.append(multistep_xi(net, xb, yb, *spec, xi, args.cfg).cpu())
        elif isinstance(spec[0], str):
            outs.append(ga.run_solver(net, xb, yb, spec[0], spec[1], args.cfg, True).cpu())
        else:
            outs.append(ga.multistep(net, xb, yb, *spec, args.cfg, True).cpu())
    z = torch.cat(outs)
    imgs = decode(load_vae(), z)
    tag = f'{args.arm}_cfg{args.cfg:g}ch4' + ('' if args.shard_size == 10000 else f'_ss{args.shard_size}') + f'_shard{args.shard}'
    if args.dino:
        import dino_common as dc  # EDM2 detector, only with --dino
        acc = dc.Accumulator()
        acc.update(imgs)
        out = 'final_ours/flowdcn/feats_dino'
        os.makedirs(out, exist_ok=True)
        acc.save(f'{out}/{args.arm}_shard{args.shard}.npz')
        print('done dino', args.arm, args.shard, flush=True)
        return
    pool, logits = inception_feats(imgs)
    np.savez(f'{F}/bench/feats/{tag}.npz', pool=pool, logits=logits)
    if args.adm:
        from adm_common import adm_activations, make_evaluator  # TF only when --adm is set
        adm_pool, adm_spatial, adm_probs = adm_activations(make_evaluator(), imgs.permute(0, 2, 3, 1).numpy())
        np.savez(f'{F}/bench/feats_adm/{tag}.npz', pool=adm_pool, spatial=adm_spatial, probs=adm_probs)
    print('done', tag, flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
