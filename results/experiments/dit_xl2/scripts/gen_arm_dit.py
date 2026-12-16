"""One shard of the 50k balanced ImageNet set (noise seed 20) through one DiT solver arm; saves torch-fidelity feats and OpenAI-ADM activations (no images kept).

NFE = guided denoiser calls (one cond+uncond pair). Arms: ddim250 (gate, discrete respaced DDIM) and EDM-form solvers <name>_N<NFE>:
euler (=DDIM, rho-7), heun (rho-7, NFE even, steps = NFE/2), dpmpp2m, dpmpp3m, unipc3 (logSNR grid), ipndm (rho-7), all from the diff-sampler solvers;
ctl_<name> reads D/controls/<name>.json (edm_cifar oc_edm control format: n, sigmas, C, optional xi).
"""
import json
import sys
from dataclasses import dataclass

import tyro

sys.path.insert(0, 'dit_xl2/scripts')
from dit_common import D, DEV, DiTEDM, SIGMA_MAX, SIGMA_MIN, S, ddim_discrete, decode, load_model, load_vae, make_pairs  # noqa: E402

sys.path.insert(0, f'{S}/protocol_audit/scripts')
sys.path.insert(0, f'{S}/adm_eval/scripts')
sys.path.append('edm_cifar/vendor/diff-sampler/diff-solvers-main')

import numpy as np  # noqa: E402
import torch  # noqa: E402

import solver_utils  # noqa: E402
import solvers  # noqa: E402
from audit_common import inception_feats  # noqa: E402

# the official DPM-Solver++/UniPC divide x0 by max(q99.5|x0|, 1) (pixel-range clamp); DiT latents exceed 1, so disable it as in solvers_edm2.py
solver_utils.dynamic_thresholding_fn_official = solver_utils.dynamic_thresholding_fn
solvers.dynamic_thresholding_fn = lambda x0: x0
solver_utils.dynamic_thresholding_fn = lambda x0: x0

SOLVERS = {
    'euler': dict(fn='euler_sampler', schedule_type='polynomial', schedule_rho=7, nfe_per_step=1),
    'ipndm': dict(fn='ipndm_sampler', schedule_type='polynomial', schedule_rho=7, nfe_per_step=1, max_order=4),
    'dpmpp3m': dict(fn='dpm_pp_sampler', schedule_type='logsnr', schedule_rho=7, nfe_per_step=1, max_order=3, predict_x0=True, lower_order_final=True),
    'dpmpp2m': dict(fn='dpm_pp_sampler', schedule_type='logsnr', schedule_rho=7, nfe_per_step=1, max_order=2, predict_x0=True, lower_order_final=True),
    'unipc3': dict(fn='unipc_sampler', schedule_type='logsnr', schedule_rho=7, nfe_per_step=1, max_order=3, predict_x0=True, lower_order_final=True, variant='bh2'),
    'heun': dict(fn='heun_sampler', schedule_type='polynomial', schedule_rho=7, nfe_per_step=2),
}


@dataclass
class Args:
    arm: str = 'euler_N5'
    cfg: float = 1.5
    shard: int = 0
    shard_size: int = 10000
    batch: int = 125
    adm: bool = False
    limit: int = 0
    pop_seed: int = 20
    tag_suffix: str = ''


def solve(dn, noise, y, arm):
    dn.y = y
    if arm.startswith('ddim250'):
        return ddim_discrete(dn.net, noise, y, 250, dn.cfg)
    if arm.startswith('ctl_'):
        sys.path.insert(0, f'{D}/ours/scripts')
        import oc_dit  # ours3 DiT rollout; imported only for control arms
        p, sig, C = oc_dit.load_control(arm[4:], DEV)
        return oc_dit.rollout(dn.net, noise, y, sig, C)
    name, nfe = arm.split('_N')[0], int(arm.split('_N')[1])
    cfg = dict(SOLVERS[name])
    fn = getattr(solvers, cfg.pop('fn'))
    per = cfg.pop('nfe_per_step')
    assert nfe % per == 0, f'{name} needs NFE divisible by {per}'
    n = nfe // per + 1
    t_steps = solver_utils.get_schedule(n, SIGMA_MIN, SIGMA_MAX, device=noise.device, schedule_type=cfg['schedule_type'], schedule_rho=cfg['schedule_rho'])
    out = fn(dn, noise, class_labels=y, **dict(cfg, num_steps=n, sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX, afs=False, t_steps=t_steps))
    return out


def main(args: Args):
    noise, y = make_pairs(args.pop_seed, 50000, balanced=True)
    sl = slice(args.shard_size * args.shard, args.shard_size * (args.shard + 1))
    noise, y = noise[sl], y[sl]
    if args.limit:
        noise, y = noise[:args.limit], y[:args.limit]
    net = load_model()
    dn = DiTEDM(net, args.cfg)
    import time
    t0 = time.time()
    z = torch.cat([solve(dn, noise[i:i + args.batch].to(DEV), y[i:i + args.batch].to(DEV), args.arm).cpu() for i in range(0, len(noise), args.batch)])
    print(f'sampling {time.time() - t0:.1f}s for {len(z)} samples, arm {args.arm}', flush=True)
    imgs = decode(load_vae(), z)
    tag = f'{args.arm}_cfg{args.cfg:g}{args.tag_suffix}' + ('' if args.shard_size == 10000 else f'_sz{args.shard_size}') + f'_shard{args.shard}'
    if args.limit:
        import torchvision
        torchvision.utils.save_image(imgs[:16].float() / 255, f'{D}/check_{args.arm}.png', nrow=8)
        print('check only, nfe per batch', dn.nfe, flush=True)
        return
    pool, logits = inception_feats(imgs)
    np.savez(f'{D}/feats/{tag}.npz', pool=pool, logits=logits)
    if args.adm:
        from adm_common import adm_activations, make_evaluator  # TF imported only with --adm
        adm_pool, adm_spatial, adm_probs = adm_activations(make_evaluator(), imgs.permute(0, 2, 3, 1).numpy())
        np.savez(f'{D}/feats_adm/{tag}.npz', pool=adm_pool, spatial=adm_spatial, probs=adm_probs)
    print('done', tag, flush=True)


if __name__ == '__main__':
    main(tyro.cli(Args))
