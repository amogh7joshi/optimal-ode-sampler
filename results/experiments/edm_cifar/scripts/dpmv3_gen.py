import argparse, os, pickle, sys
import numpy as np
import PIL.Image
import torch

V = "/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/edm_cifar/vendor/b2"
sys.path.insert(0, f"{V}/DPM-Solver-v3/codebases/edm")
from samplers.dpm_solver_v3 import DPM_Solver_v3
from samplers.utils import NoiseScheduleEDM, model_wrapper

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, required=True)
p.add_argument("--outdir", required=True)
p.add_argument("--pkl", required=True)
p.add_argument("--n", type=int, default=50000)
p.add_argument("--batch", type=int, default=500)
a = p.parse_args()
dev = "cuda"
net = pickle.load(open(a.pkl, "rb"))["ema"].to(dev)
ns = NoiseScheduleEDM()
sub = "0.002_80.0_1200_1024" if a.steps < 10 else "0.002_80.0_120_4096"
stats = f"{V}/ckpt/dpmv3/statistics/edm-cifar10-32x32-uncond-vp/{sub}"
solver = DPM_Solver_v3(stats, ns, steps=a.steps, t_start=80.0, t_end=0.002, skip_type="logSNR", device=dev)
os.makedirs(a.outdir, exist_ok=True)
for s0 in range(0, a.n, a.batch):
    seeds = list(range(s0, min(a.n, s0 + a.batch)))
    lat = torch.stack([torch.randn(net.img_channels, net.img_resolution, net.img_resolution, generator=torch.Generator(dev).manual_seed(s), device=dev) for s in seeds])
    lat = lat.to(torch.float64) * 80.0
    fn = model_wrapper(net, ns, None)
    with torch.no_grad():
        x = solver.sample(fn, lat, order=3, p_pseudo=a.steps <= 5, use_corrector=a.steps <= 6, c_pseudo=False, lower_order_final=True)
    img = ((x + 1) / 2 * 255).clip(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    for s, im in zip(seeds, img):
        PIL.Image.fromarray(im, "RGB").save(f"{a.outdir}/{s:06d}.png")
