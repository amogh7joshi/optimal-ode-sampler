"""50k ADM generation shards for the LD3 / AMED grid arms on SiT-XL/2 (g1375c4) and FlowDCN-XL, mirroring bench/gen_arm.py / gen_arm_fdcn.py: same 50k balanced set (noise seed 20),
10k shards, VAE decode, Inception pool+logits to <model>/bench/feats and ADM activations to <model>/bench/feats_adm as <arm>_cfg1.375ch4_shard<s>.npz, arm = grid_<method>_N<n>_s<seed>."""
import argparse
import sys

sys.path.insert(0, 'sit_xl2/grid/scripts')
sys.path.insert(0, 'sit_xl2/protocol_audit/scripts')
sys.path.insert(0, 'sit_xl2/adm_eval/scripts')

import numpy as np
import torch

import flow_learned as fl
import sit_common as sc
from adm_common import adm_activations, make_evaluator
from audit_common import inception_feats


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['sit', 'fdcn'], required=True)
    p.add_argument('--method', choices=['ld3', 'amed'], required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--shards', type=int, nargs='+', required=True)
    p.add_argument('--batch', type=int, default=125)
    p.add_argument('--sigma-max', type=float, default=80.0)
    p.add_argument('--init', action='store_true', help='untrained LD3 init grid (uniform logSNR UniPC-3), no trained checkpoint; seed ignored')
    p.add_argument('--init-grid', choices=['logsnr', 'uniform_t'], default='logsnr')
    a = p.parse_args()
    fl.set_sigma_max(a.sigma_max)
    fl.set_init_grid(a.init_grid)
    net, vel = fl.load_net(a.model)
    if a.init:
        tr, _, ns, solver = fl.ld3_setup()
        t1, t2 = fl.ld3_grid(tr, ns, *fl.ld3_init_params(a.n, ns))
        sampler = fl.LD3Sampler(solver, ns, fl.FlowDenoiser(net, vel), t1, t2)
    else:
        sampler = fl.make_sampler(a.model, a.method, a.n, a.seed, net, vel)
    vae = sc.load_vae()
    ev = make_evaluator()
    noise_all, y_all = sc.make_pairs(20, 50000, balanced=True)
    arm = f'grid_ld3init_{fl.SUFFIX[1:] or "s80"}_N{a.n}' if a.init else f'grid_{a.method}{fl.SUFFIX.replace("_", "")}_N{a.n}_s{a.seed}'
    if a.init_grid == 'uniform_t':
        arm = f'grid_ld3ut_N{a.n}_s{a.seed}'
    bench = f'{fl.model_root(a.model)}/bench'
    for s in a.shards:
        noise, y = noise_all[10000 * s:10000 * (s + 1)], y_all[10000 * s:10000 * (s + 1)]
        z = torch.cat([sampler(noise[i:i + a.batch].to(fl.DEV), y[i:i + a.batch].to(fl.DEV)).cpu() for i in range(0, len(noise), a.batch)])
        imgs = sc.decode(vae, z)
        tag = f'{arm}_cfg1.375ch4_shard{s}'
        pool, logits = inception_feats(imgs)
        np.savez(f'{bench}/feats/{tag}.npz', pool=pool, logits=logits)
        adm_pool, adm_spatial, adm_probs = adm_activations(ev, imgs.permute(0, 2, 3, 1).numpy())
        np.savez(f'{bench}/feats_adm/{tag}.npz', pool=adm_pool, spatial=adm_spatial, probs=adm_probs)
        print('done', a.model, tag, flush=True)


if __name__ == '__main__':
    main()
