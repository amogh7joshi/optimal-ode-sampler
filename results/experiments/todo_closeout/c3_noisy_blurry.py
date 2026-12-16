"""C3. Noisy or blurry? SiT-XL/2 (CFG 1.375), NFE 4, S2 controls of the CFG study trained on paired latent MSE with free vs fixed
endpoint (and the MMD free-endpoint control for comparison), seeds 123-125, against the teacher (Euler 250) sample of the same noise.

On the first n = 1000 noises of the test split:
- corr_z: per-sample Pearson correlation between the final latent x_i and its starting noise z_i (all 4x32x32 elements), mean and
  sd over samples; corr_resid_z: the same for the error x_i - ref_i. Teacher row: corr(ref_i, z_i).
- Radially averaged power spectrum of the decoded images (grayscale 0.299 R + 0.587 G + 0.114 B, 0-255, mean-subtracted per
  image, |FFT|^2 summed over images and divided by their count, averaged over integer radius r = rint(|f|) in cycles per image,
  r = 0..128), as src/analysis.py Spectrum; ratio_to_teacher per radius; hf_fraction = power at r > 64 / power at r >= 1 and
  hf_ratio to the teacher's; also the latent spectrum (channels pooled). Plot: c3_spectra.png.
- 16 decoded samples (test noises 0-15) per arm (seed 123 controls) and the teacher: c3_samples.png (rows: teacher, MSE free,
  MSE fixed, MMD free).
Writes c3_noisy_blurry.json in the main checkout's results/experiments/todo_closeout/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import analysis  # noqa: E402
import backbones  # noqa: E402
from provenance import stamp  # noqa: E402

MAIN = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
CTL = MAIN / "results/experiments/cfg_ablation/controls"
OUT = MAIN / "results/experiments/todo_closeout"
ARMS = dict(mse_free="paired MSE, free endpoint", mse_fixed="paired MSE, fixed endpoint", mmd_free="MMD, free endpoint")
SEEDS, N, SHOW, DECODE = (123, 124, 125), 1000, 16, 25  # DECODE: VAE batch (fits a 24 GB L4)


def radial(power: torch.Tensor, count: int) -> np.ndarray:
    size = power.shape[-1]
    fr = torch.fft.fftfreq(size, device=power.device, dtype=torch.float64) * size
    r = torch.sqrt(fr[:, None] ** 2 + fr[None] ** 2).round().long().flatten()
    return (torch.bincount(r, weights=power.flatten()) / torch.bincount(r).double() / count).cpu().numpy()[: size // 2 + 1]


@torch.no_grad()
def measure(backbone, x: torch.Tensor, noise: torch.Tensor, ref: torch.Tensor) -> dict:
    def corr(a, b):
        a, b = a.flatten(1).double(), b.flatten(1).double()
        a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
        c = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))
        return dict(mean=float(c.mean()), sd=float(c.std()))

    img, lat = analysis.Spectrum(), analysis.Spectrum()
    for i in range(0, len(x), DECODE):
        p = backbone.pixels(x[i:i + DECODE]).double()
        img.add(0.299 * p[:, 0] + 0.587 * p[:, 1] + 0.114 * p[:, 2])
        lat.add(x[i:i + DECODE])
    ri, rl = radial(img.power, img.count), radial(lat.power, lat.count)
    size = img.power.shape[-1]
    return dict(corr_z=corr(x, noise), corr_resid_z=corr(x - ref, noise), paired_mse=float((x.double() - ref.double()).square().mean()),
                latent_var=float(x.double().var(0).mean()),
                image_radial=ri.tolist(), latent_radial=rl.tolist(),
                image_hf_fraction=float(ri[size // 4 + 1:].sum() / ri[1:].sum()), latent_hf_fraction=float(rl[x.shape[-1] // 4 + 1:].sum() / rl[1:].sum()))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    backbone = backbones.load("sit")
    data = backbone.split("test")
    noise, label, ref = data["noise"][:N], data["label"][:N], data["ref"][:N]
    res = dict(teacher=measure(backbone, ref, noise, ref))
    res["teacher"]["corr_resid_z"] = None  # x - ref = 0
    show = {"teacher (Euler 250)": backbone.pixels(ref[:SHOW]).cpu()}
    for arm, label_text in ARMS.items():
        for seed in SEEDS:
            path = CTL / f"g1.375_N4_{arm}_s{seed}.json"
            saved = json.loads(path.read_text())
            vf = analysis.detached(analysis.as_point(saved, backbone.device).velocity())
            x = analysis.samples(backbone, vf, noise, label)
            r = measure(backbone, x, noise, ref)
            r.update(arm=arm, description=label_text, seed=seed, control=str(path.relative_to(MAIN)), sigma_N=float(analysis.level(vf.t[-1])))
            for k in ("image", "latent"):
                r[f"{k}_hf_ratio"] = r[f"{k}_hf_fraction"] / res["teacher"][f"{k}_hf_fraction"]
                r[f"{k}_radial_ratio"] = (np.array(r[f"{k}_radial"]) / np.array(res["teacher"][f"{k}_radial"])).tolist()
            res[f"{arm}_s{seed}"] = r
            print(json.dumps({k: r[k] for k in ("arm", "seed", "sigma_N", "corr_z", "image_hf_ratio", "latent_hf_ratio", "paired_mse")}), flush=True)
            if seed == SEEDS[0]:
                show[label_text] = backbone.pixels(x[:SHOW]).cpu()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "c3_noisy_blurry.json").write_text(json.dumps(stamp(dict(results=res, n=N, plain_name="noisy vs blurry check, SiT NFE 4 paired MSE",
                                                                    registry_row="none", definitions=__doc__)), indent=1))
    # 16 samples per row
    rows = [torch.cat(list(v.permute(0, 2, 3, 1)), 1).numpy() for v in show.values()]
    fig, axes = plt.subplots(len(rows), 1, figsize=(24, 1.7 * len(rows)))
    for ax, (name, im) in zip(axes, zip(show, rows)):
        ax.imshow(im)
        ax.set_axis_off()
        ax.set_title(name, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "c3_samples.png", dpi=110)
    # spectra
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = dict(mse_free="#c0392b", mse_fixed="#2471a3", mmd_free="#7d7d7d")
    for ax, k in zip(axes, ("image", "latent")):
        for arm in ARMS:
            for i, seed in enumerate(SEEDS):
                y = res[f"{arm}_s{seed}"][f"{k}_radial_ratio"]
                ax.plot(range(1, len(y)), y[1:], color=colors[arm], lw=1, alpha=0.8, label=ARMS[arm] if i == 0 else None)
        ax.axhline(1, color="k", lw=0.6)
        ax.set_yscale("log")
        ax.set_xlabel("radius (cycles per image)")
        ax.set_ylabel("power / teacher power")
        ax.set_title(f"{k} radially averaged power vs teacher")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "c3_spectra.png", dpi=120)


if __name__ == "__main__":
    main()
