"""Mechanism check in float64 on CPU (one 128x128 SD-VAE decode + DINOv2 features, [CLS ; mean patch]): forward-over-reverse
vs central differences of exact vjps, d/dx (lam . phi(x)) along dx, with and without the pixel clamp(0, 1); counts the
pixels whose clamp-free value crosses a bound inside [x - h dx, x + h dx]. Run from the repo root."""
import json
import sys

import torch
import torch.nn.functional as F
from torch.func import vjp

sys.path.insert(0, "src")
sys.modules.setdefault("flash_attn", None)
import hessian as hs  # noqa: E402
import objective as obj  # noqa: E402
from diffusers import AutoencoderKL  # noqa: E402

torch.manual_seed(0)
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").eval().requires_grad_(False).double()
feat = obj.Features("cpu")
net, mean, std = feat.net.double(), feat.mean.double(), feat.std.double()
decode = lambda x: vae.decode(x / 0.18215).sample / 2 + 0.5  # noqa: E731


def fe(im):
    x = F.interpolate(im, size=(224, 224), mode="bicubic", antialias=True, align_corners=False)
    out = net.forward_features((x - mean) / std)
    return torch.cat([F.normalize(out["x_norm_clstoken"], dim=-1), F.normalize(out["x_norm_patchtokens"].mean(1), dim=-1)], -1)


x = torch.randn(1, 4, 16, 16, dtype=torch.float64)
dx = torch.randn_like(x) / 16  # unit-norm direction in the latent
res = {}
with hs.math_attention(), torch.no_grad():
    y = decode(x)
res["pixel_frac_at_or_beyond"] = float(((y <= 0) | (y >= 1)).double().mean())
for clamp in (False, True):
    phi = (lambda u: fe(decode(u).clamp(0, 1))) if clamp else (lambda u: fe(decode(u)))
    with hs.math_attention():
        lam = torch.randn(1, 1536, dtype=torch.float64)
        dgx = hs._for(phi, x, dx, lam, torch.zeros_like(lam))[3]
        g = lambda u: vjp(phi, u)[1](lam)[0]  # noqa: E731
        r = res[f"clamp{int(clamp)}"] = {}
        for h in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 1e-6):
            fd = (g(x + h * dx) - g(x - h * dx)) / (2 * h)
            with torch.no_grad():
                yp, ym = decode(x + h * dx), decode(x - h * dx)
            cross = int((((yp > 0) != (ym > 0)) | ((yp < 1) != (ym < 1))).sum())
            r[f"{h:g}"] = dict(rel_fd_vs_for=float((fd - dgx).norm() / dgx.norm()), pixels_crossing=cross)
            print(clamp, h, r[f"{h:g}"], flush=True)
json.dump(res, open("results/experiments/second_order/out/cpu_clamp_fd.json", "w"), indent=1)
