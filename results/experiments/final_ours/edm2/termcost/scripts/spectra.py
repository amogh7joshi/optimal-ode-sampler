"""Radially averaged power spectra of the EDM2 termcost arms vs the Heun teacher (1000 test noises, s123 EMA, N4/N6); forward only."""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

OC = Path(__file__).resolve().parents[3].parent
sys.path.insert(0, str(OC / 'edm2_img512' / 'structure' / 'scripts'))
import structure as st  # noqa: E402

TC = OC / 'final_ours' / 'edm2' / 'termcost'
ARMS = {'mmd_free': ('final_ours/edm2/controls', 'finB'), 'mmd_fixed': ('final_ours/edm2/termcost/controls', 'tc_mmdfix'),
        'mse_free': ('final_ours/edm2/termcost/controls', 'tc_msefree'), 'mse_fixed': ('final_ours/edm2/termcost/controls', 'tc_msefix')}
NBANDS = 8


class Radial:
    """Accumulates the radially averaged power spectrum of mean-subtracted 2-D fields."""

    def __init__(self, size: int):
        fy, fx = np.meshgrid(np.fft.fftfreq(size) * size, np.fft.fftfreq(size) * size, indexing='ij')
        self.r = torch.tensor(np.rint(np.sqrt(fx ** 2 + fy ** 2)).astype(np.int64)).flatten()
        self.nr = int(self.r.max()) + 1
        self.cnt = torch.bincount(self.r, minlength=self.nr).double()
        self.acc, self.n = torch.zeros(self.nr, dtype=torch.float64), 0

    def add(self, x: torch.Tensor) -> None:
        x = x.double().cpu()
        x = x - x.mean(dim=(-2, -1), keepdim=True)
        p = torch.fft.fft2(x).abs().pow(2).flatten(-2)
        p = p.reshape(-1, p.shape[-1])
        for row in p:
            self.acc += torch.bincount(self.r, weights=row, minlength=self.nr)
            self.n += 1

    def spectrum(self) -> np.ndarray:
        return (self.acc / self.cnt / max(self.n, 1)).numpy()


def bands(spec: np.ndarray, rmax: int):
    edges = np.geomspace(1, rmax, NBANDS + 1)
    r = np.arange(len(spec))
    out = [float(spec[(r >= lo) & (r < hi if i < NBANDS - 1 else r <= hi)].mean()) for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]))]
    return out, edges.tolist()


def gray(img: torch.Tensor) -> torch.Tensor:
    img = img.double()
    return 0.299 * img[:, 0] + 0.587 * img[:, 1] + 0.114 * img[:, 2]


def run(ctx, p, noise, labels, ref, bs=50):
    lat, im = Radial(64), Radial(512)
    with torch.no_grad():
        for i in range(0, len(noise), bs):
            if p is None:
                y = ref[i:i + bs].to(st.DEV)
            else:
                a, B, tau = (torch.tensor(p[k], dtype=torch.float32, device=st.DEV) for k in ('a', 'B', 'tau'))
                y = st.tab_rollout(ctx['net'], ctx['gnet'], ctx['w'], noise[i:i + bs].to(st.DEV), labels[i:i + bs].to(st.DEV), a, B, tau)
            lat.add(y.float())
            im.add(gray(st.ec.decode(ctx['encoder'], y.float())))
    return lat.spectrum(), im.spectrum()


def main() -> None:
    ctx = st.oc.load_ctx(st.DEV)
    noise, labels, ref = st.de.load_split(ctx, str(st.oc.REFS), 'test')[:3]
    t_lat, t_img = run(ctx, None, noise, labels, ref)
    tl, el = bands(t_lat, 32)
    ti, ei = bands(t_img, 256)
    res = dict(n_samples=len(noise), mean_subtracted='yes: per-image (latent: per sample and channel) spatial mean subtracted before the FFT',
               latent='u_N = returned y, 4x64x64, spectrum averaged over the 4 channels', image='decoded RGB -> grayscale 0.299R+0.587G+0.114B, 512x512, 0-255 scale',
               radius_units='cycles per image (integer radius bins)', latent_band_edges=el, image_band_edges=ei,
               teacher=dict(latent_band_power=tl, image_band_power=ti))
    for n in (4, 6):
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for arm, (d, pre) in ARMS.items():
            p = json.load(open(OC / d / f'{pre}_N{n}_s123_ema.json'))
            s_lat, s_img = run(ctx, p, noise, labels, ref)
            bl, _ = bands(s_lat, 32)
            bi, _ = bands(s_img, 256)
            rl, ri = [x / t for x, t in zip(bl, tl)], [x / t for x, t in zip(bi, ti)]
            res[f'N{n}_{arm}'] = dict(a_N=p['a'][-1], latent_ratio_to_teacher=rl, image_ratio_to_teacher=ri, latent_band_power=bl, image_band_power=bi)
            print(n, arm, [round(x, 3) for x in rl], [round(x, 3) for x in ri], flush=True)
            cl = [np.sqrt(el[i] * el[i + 1]) for i in range(NBANDS)]
            ci = [np.sqrt(ei[i] * ei[i + 1]) for i in range(NBANDS)]
            axs[0].plot(cl, rl, marker='o', label=arm)
            axs[1].plot(ci, ri, marker='o', label=arm)
        for ax, t in zip(axs, ('latent u_N (4 ch avg)', 'decoded grayscale')):
            ax.set_xscale('log')
            ax.axhline(1.0, color='k', lw=0.8)
            ax.set_xlabel('radial frequency (cycles / image)')
            ax.set_ylabel('power / teacher power')
            ax.set_title(f'EDM2 N{n} s123: {t}')
            ax.legend()
        fig.tight_layout()
        fig.savefig(TC / f'spectra_ratio_N{n}.png', dpi=120)
        plt.close(fig)
    json.dump(res, open(TC / 'spectra.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
