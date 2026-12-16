"""float64 CPU check of the guided EDM2 denoiser D = gnet + 1.4 (net - gnet) (data/models/edm2, fp16 off): forward-over-reverse
d/d(u, sigma) (lam . D(u, sigma)) along (du, dsigma) vs central differences of exact vjps. Run from the repo root."""
import json
import pickle
import sys

import torch

sys.path.insert(0, "src")
sys.path.insert(0, "third_party/edm2")
import hessian as hs  # noqa: E402
from torch.func import vjp  # noqa: E402

torch.manual_seed(0)
nets = []
for f in ("edm2-img512-s-2147483-0.025.pkl", "edm2-img512-xs-uncond-2147483-0.025.pkl"):
    with open(f"data/models/edm2/{f}", "rb") as fh:
        n = pickle.load(fh)["ema"].requires_grad_(False).double().eval()
    n.use_fp16 = False
    nets.append(n)
net, gnet = nets
y = torch.zeros(1, 1000, dtype=torch.float64)
y[0, 207] = 1
res = {}
for sig in (5.0, 0.5):
    u = torch.randn(1, 4, 64, 64, dtype=torch.float64) * (1 + sig ** 2) ** 0.5
    s = torch.tensor(sig, dtype=torch.float64)
    du, ds = torch.randn_like(u) / 128, torch.tensor(0.1 * sig, dtype=torch.float64)

    def D(uu, ss):
        return gnet(uu, ss, y).lerp(net(uu, ss, y), 1.4)

    lam = torch.randn(1, 4, 64, 64, dtype=torch.float64)

    def both(x):
        return vjp(D, x[0], x[1])[1](lam)

    def g(x):
        a, b = vjp(D, *x)[1](lam)
        return torch.cat([a.flatten(), b.view(1)])

    with torch.no_grad():
        D(u, s)  # populate module caches outside the transforms (EDM2 resample filters)
    out = hs._for(lambda x: D(*x), (u, s), (du, ds), lam, torch.zeros_like(lam))
    ref = torch.cat([out[3][0].flatten(), out[3][1].view(1)])
    r = res[f"sigma{sig}"] = {}
    for h in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        fd = (g((u + h * du, s + h * ds)) - g((u - h * du, s - h * ds))) / (2 * h)
        r[f"{h:g}"] = float((fd - ref).norm() / ref.norm())
        print(sig, h, r[f"{h:g}"], flush=True)
json.dump(res, open("results/experiments/second_order/out/cpu_edm2_fd.json", "w"), indent=1)
