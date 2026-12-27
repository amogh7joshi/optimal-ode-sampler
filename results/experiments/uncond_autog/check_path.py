"""Directive J, J0b: does our EDM2 code path run the unconditional autoguided preset with an empty label?

python results/experiments/uncond_autog/check_path.py --out OUT.json [--count 16] [--panel PANEL.png]
One teacher batch (seeds 0..count-1): latents and uint8 images of generate_images.py (preset arguments read from its config_presets, its own
noise, sampler and decoder) against our path: backbone.eval_inputs noise, backbone.denoise with y = None, the Heun loop of
src/endpoint.py at 32 steps, backbone.outputs. Ours is run with TF32 off (as generate_images.py) and on (our setting for J2 / J3).
Also: the guided denoiser alone on identical inputs, how much of the gap is the fp32 rounding of the noise levels, and the calls counted at each network (nominal 63 + 63).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
import backbones  # noqa: E402
import endpoint  # noqa: E402
from provenance import stamp  # noqa: E402


def gap(a: torch.Tensor, b: torch.Tensor) -> dict:
    d = (a.double() - b.double()).abs()
    return dict(max_abs=float(d.max()), mean_abs=float(d.mean()), relative_l2=float((a.double() - b.double()).norm() / b.double().norm()), equal=bool(torch.equal(a, b)))


@torch.no_grad()
def main(out: str, count: int, panel: str | None) -> None:
    bb = backbones.load("edm2_uncond_autog")
    import generate_images as gi  # on sys.path through the backbone

    preset, seen = gi.config_presets[bb.preset], {}
    files = [Path(preset[k]).name for k in ("net", "gnet")]
    assert files == [bb.main_file, bb.guide_file] and preset["guidance"] == bb.guidance, (preset, bb.guidance)

    def record(net, noise, **kw):
        seen["latents"] = gi.edm_sampler(net, noise, **kw)
        return seen["latents"]

    torch.backends.cuda.matmul.allow_tf32 = False
    gi.dist.init()
    theirs = next(iter(gi.generate_images(net=preset["net"], gnet=preset["gnet"], guidance=preset["guidance"], seeds=range(count),
                                         max_batch_size=count, sampler_fn=record)))
    z, y = bb.eval_inputs(torch.arange(count))
    assert y is None
    result = dict(preset=bb.preset, files=files, guidance=bb.guidance, count=count, gpu=torch.cuda.get_device_name(), noise=gap(z, theirs.noise),
                  latent_rms=float(seen["latents"].square().mean().sqrt()))
    calls = dict(main=0, guide=0)
    for key, net in (("main", bb.net), ("guide", bb.guide)):
        net.register_forward_pre_hook(lambda *_, key=key: calls.__setitem__(key, calls[key] + 1))
    for tf32 in (False, True):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        calls.update(main=0, guide=0)
        x = endpoint.heun_truncated(bb, z, None, [bb.a_end], steps=32)[bb.a_end][1]  # D at sigma_min = the Euler step to 0
        result[f"ours_tf32_{'on' if tf32 else 'off'}"] = dict(calls=dict(calls), latents=gap(x, seen["latents"]), images_uint8=gap(bb.outputs(x), theirs.images))
    torch.backends.cuda.matmul.allow_tf32 = False
    # What is the gap of our Heun loop? Our grid is computed in fp64 and rounded, theirs in fp32 (levels differ by ~1e-7 relative).
    r = 1 / 7
    i = torch.arange(32, dtype=torch.float32, device="cuda")
    grid = (80 ** r + i / 31 * (0.002 ** r - 80 ** r)) ** 7
    ours = torch.tensor(bb.grid(31), dtype=torch.float32, device="cuda")
    result["grid_max_relative_difference"] = float((grid / ours - 1).abs().max())
    bb.grid = lambda n: grid.cpu().numpy()  # exactly the levels of generate_images.py
    x2 = endpoint.heun_truncated(bb, z, None, [float(grid[-1])], steps=32)[float(grid[-1])][1]
    result["ours_with_their_grid"] = gap(x2, seen["latents"])
    result["theirs_with_noise_changed_by_1e-6_relative"] = gap(bb.published(z * (1 + 1e-6)), seen["latents"])
    result["ours_per_image_max_abs"] = (x - seen["latents"]).abs().flatten(1).max(1).values.tolist()
    result["published_method"] = gap(bb.published(z), seen["latents"])  # what evaluate.py --solver published samples
    result["denoiser"] = {}
    for sigma in (80.0, 5.0, 0.5, 0.002):
        s = torch.tensor(sigma, device="cuda")
        u = seen["latents"] + s * z
        net, gnet = bb.net(u, s, None).float(), bb.guide(u, s, None).float()
        result["denoiser"][str(sigma)] = gap(bb.denoise(u, s, None), gnet.lerp(net, preset["guidance"]))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(stamp(result), indent=1))
    print(json.dumps(result, indent=1))
    if panel:
        from torchvision.utils import save_image

        save_image(torch.cat([theirs.images[:8], bb.outputs(x)[:8]]).float() / 255, panel, nrow=8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=16)
    ap.add_argument("--panel", help="PNG: top row generate_images.py, bottom row ours (TF32 on)")
    main(**vars(ap.parse_args()))
