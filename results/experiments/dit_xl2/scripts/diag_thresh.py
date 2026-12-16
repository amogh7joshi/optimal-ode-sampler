"""Latent RMSE of N10 arms against a DDIM-250 reference on 64 grid noises, with the diff-solvers x0 dynamic thresholding on vs off."""
import sys

sys.path.insert(0, 'dit_xl2/scripts')
import gen_arm_dit as g  # noqa: E402

import torch  # noqa: E402

THRESH_ON = g.solver_utils.__dict__['dynamic_thresholding_fn_official']


def set_thresh(on):
    fn = THRESH_ON if on else (lambda x0: x0)
    g.solvers.dynamic_thresholding_fn = fn
    g.solver_utils.dynamic_thresholding_fn = fn


def main():
    noise, y = g.make_pairs(20, 50000, balanced=True)
    idx = torch.arange(0, 50000, 50000 // 64)[:64]
    noise, y = noise[idx].to(g.DEV), y[idx].to(g.DEV)
    dn = g.DiTEDM(g.load_model(), 1.5)
    dn.y = y
    ref = g.ddim_discrete(dn.net, noise, y, 250, 1.5)
    q = torch.quantile(ref.abs().reshape(len(ref), -1), 0.995, dim=1)
    print(f'ref latent std {ref.std():.3f}, per-sample q99.5|x0| median {q.median():.3f} min {q.min():.3f} (threshold divides x0 by max(q,1))', flush=True)
    for on in (True, False):
        set_thresh(on)
        for arm in ('euler_N10', 'ipndm_N10', 'dpmpp2m_N10', 'dpmpp3m_N10', 'unipc3_N10'):
            out = g.solve(dn, noise, y, arm)
            rmse = (out - ref).pow(2).mean().sqrt().item()
            print(f'thresh={on!s:5} {arm:12} rmse_vs_ddim250 {rmse:.4f}  out std {out.std():.3f}', flush=True)


if __name__ == '__main__':
    main()
