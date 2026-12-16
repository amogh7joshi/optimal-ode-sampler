"""Output-convention check of a learned control: what does evaluate.py's sampler return, versus the raw terminal state and D(x_N, sigma_N)?

Usage (run from the repo root, one GPU; the toys also run on CPU):
  python results/experiments/integrity_d0/scripts/output_check.py --model sit_cfg1.375 --control results/experiments/cfg_ablation/controls/g1.375_N4_mmd_free_s123.json --out results/experiments/integrity_d0/output_check_sit_g1.375_N4_S2.json
  python results/experiments/integrity_d0/scripts/output_check.py --model edm2 --control results/experiments/endpoint/controls/edm2_N4_s123_A1.json --out results/experiments/integrity_d0/output_check_edm2_N4_A1.json
  python results/experiments/integrity_d0/scripts/output_check.py --model sit --control results/experiments/final_ours/sit/controls/B_N4_s123_ema.json --out results/experiments/integrity_d0/output_check_sit_B_N4.json

Noises: the first --n (default 256) entries of backbone.split(--split) (default 'test'; 'val' is the split training selected on),
with its labels. A control with a "space" key (train.py --space) goes through control_spaces.load + velocity_form.generate/rollout,
a tableau control (a, B[, s, afs]) through tableau.load + shooting.generate / tableau.rollout, exactly as scripts/evaluate.py.

  a = the returned sample (what evaluate.py decodes and scores), in the model's sample space (latents for SiT / EDM2; for SiT
      a = u_N / (1 + sigma_N) = x_t at flow time t_N, backbone.sample_from).
  b = the raw terminal state u_N in VE coordinates (u = clean + sigma noise; for flow u = x_t / t), before sample_from.
  b_s = backbone.sample_from(b, sigma_N) (= a up to round-off; reported as a_vs_b_sample_from_maxabs, a consistency check).
  c2 (space controls only) = D(u_N, noise coefficient of u_N); equals c for S1/S2 and for tableau controls; for S3/S4 of a flow
      the velocity form keeps t_N ~ 1 (sigma_N = 1e-5) while u_N carries noise a_N z with a_N from velocity_to_denoiser (~0.01-0.05).
  c = D(u_N, sigma_N): one extra backbone.denoise call at the terminal level (the clean-sample estimate; also the sample
      sample_from would give at sigma = 0).
Reported: RMS(a-b), RMS(a-c), RMS(b-c), RMS(a), RMS(b), RMS(c) (root of the mean over all elements of the squared difference),
RMS(b_s-c), sigma_N and sum of the last tableau row. For EDM backbones sample_from is the identity, so a == b exactly.
Writes JSON to --out (default: printed only).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
import backbones  # noqa: E402
import control_spaces  # noqa: E402
import shooting  # noqa: E402
import tableau  # noqa: E402
import velocity_form  # noqa: E402


def rms(x: torch.Tensor) -> float:
    return float(x.double().square().mean().sqrt())


@torch.no_grad()
def run_chunk(backbone, saved: dict, control: str, z, y, ctx: dict):
    """(a, b, c, sigma_N, extra) for one chunk of noise z / labels y."""
    if "space" in saved:
        vf = ctx.setdefault("vf", control_spaces.load(control, backbone.device)[0])
        a = velocity_form.generate(backbone, vf, z, y)  # evaluate.py: space controls
        x = velocity_form.rollout(lambda u, s: backbone.denoise(u, s, y), z, vf)  # x_N at flow time t_N
        t_end = vf.t[-1].to(z.device)
        b = x / t_end  # VE state u_N
        sigma = velocity_form.level(t_end).to(z.dtype)
        coeff = velocity_form.velocity_to_denoiser(vf).a[-1].to(z.dtype)  # noise coefficient of u_N (= sigma_N for S1/S2; S3/S4 of a flow keep t_N ~ 1)
        c2 = backbone.denoise(b, coeff, y)
        extra = dict(kind="space", space=saved["space"], nfe=vf.n, t_N=float(t_end), noise_coeff_N=float(coeff), c2=c2)
    else:
        a_, B_, meta = ctx.setdefault("tab", tableau.load(control, backbone.device))
        s, afs = meta.get("s"), bool(meta.get("afs"))  # evaluate.py: tableau controls
        a = shooting.generate(backbone, a_, B_, z, y, s=s, afs=afs)
        b = tableau.rollout(lambda u, l: backbone.denoise(u, l, y), z, a_, B_, False, s, afs)  # u_N = a_N z + sum_j B[N, j] D_j
        sigma = a_[-1]
        extra = dict(kind="tableau", nfe=B_.shape[1] - afs, afs=afs, has_s=s is not None, last_row=[float(v) for v in B_[-1]],
                     last_row_sum=float(B_[-1].sum()), one_minus_aN_over_a0=float(1 - a_[-1] / a_[0]))
        if "tau" in meta:  # evaluate.py ignores "tau" (reads only "s"); flag controls where they differ
            extra["tau_equals_a"] = bool(torch.allclose(torch.tensor(meta["tau"], dtype=torch.float32, device=a_.device), a_[: len(meta["tau"])], rtol=1e-4))
    c = backbone.denoise(b, sigma, y)
    return a, b, c, sigma, extra


def main(model: str, control: str, split: str, n: int, out: str | None) -> None:
    backbone = backbones.load(model)
    saved = json.loads(Path(control).read_text())
    assert "space" in saved or "a" in saved, "needs a space or tableau control (learned baselines with an official sampler are not covered)"
    data = backbone.split(split)
    z_all, y_all = data["noise"][:n], None if data["label"] is None else data["label"][:n]
    ctx, chunks, extra, sigma = {}, [], {}, None
    bs = min(backbone.sample_batch, 64)
    for i in range(0, len(z_all), bs):
        z, y = z_all[i:i + bs], None if y_all is None else y_all[i:i + bs]
        a, b, c, sigma, extra = run_chunk(backbone, saved, control, z, y, ctx)
        c2 = extra.pop("c2", None)
        chunks.append((a.float().cpu(), b.float().cpu(), c.float().cpu(), (c if c2 is None else c2).float().cpu()))
        extra_last = extra
    a, b, c, c2 = (torch.cat(v) for v in zip(*chunks))
    extra = extra_last
    if extra["kind"] == "space":
        extra.update(rms_a_minus_c_at_noise_coeff=rms(a - c2), rms_b_minus_c_at_noise_coeff=rms(b - c2))
    sigma_n = float(sigma)
    b_s = backbone.sample_from(b.to(backbone.device), torch.tensor(sigma_n, device=backbone.device)).cpu()
    res = dict(model=model, control=control, split=split, n=len(a), noise="first %d of backbone.split('%s')['noise']" % (len(a), split),
               sigma_N=sigma_n, rms_a_minus_b=rms(a - b), rms_a_minus_c=rms(a - c), rms_b_minus_c=rms(b - c), rms_a=rms(a), rms_b=rms(b), rms_c=rms(c),
               rms_bs_minus_c=rms(b_s - c), a_vs_b_sample_from_maxabs=float((a - b_s).abs().max()),
               sample_from_is_identity=bool(torch.equal(a, b)), **extra)
    print(json.dumps(res, indent=1))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=backbones.BACKBONES, required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--split", choices=("val", "test"), default="test")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--out")
    main(**vars(ap.parse_args()))
