"""Shared EDM CIFAR-10 utilities for the few-step sampler study.

API (all paths local, no network):
  load_net(device)                      -> EDM VP uncond CIFAR-10 denoiser D(x, sigma) (ema, eval)
  edm_sigmas(n, rho=7)                  -> [n] schedule sigma 80 -> 0.002 (n timestamps)
  pf_ode_slope(net, x, sigma)           -> dx/dsigma = (x - D(x, sigma)) / sigma  (EDM PF-ODE)
  edm_heun(net, latents, num_steps)     -> official EDM Heun (rho 7, final sigma 0), NFE = 2*num_steps-1
  diff_sampler(solver, **kw)            -> sampler_fn using the official diff-sampler solvers (see SOLVERS)
  gen(sampler_fn, net, seeds, batch)    -> uint8 numpy [N,32,32,3], per-seed noise as in EDM generate.py
  fid(images_uint8)                     -> FID vs the EDM CIFAR-10 reference stats (Inception from local pkl)
  log_result(path, **fields)            -> append one JSON line to results.jsonl
A sampler_fn(net, latents) maps unit-normal latents (the sampler scales by sigma_max) to images in [-1, 1].
"""
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import torch

E = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E / "vendor/diff-sampler/diff-solvers-main"))
import dnnlib  # noqa: E402
import solver_utils  # noqa: E402
import solvers  # noqa: E402

CKPT = E / "ckpt"
NET_PKL = CKPT / "edm-cifar10-32x32-uncond-vp.pkl"
REF_NPZ = CKPT / "cifar10-32x32.npz"
INCEPTION_PKL = CKPT / "inception-2015-12-05.pkl"
SIGMA_MIN, SIGMA_MAX = 0.002, 80.0

spec = importlib.util.spec_from_file_location("edm_generate", E / "vendor/edm/generate.py")
edm_generate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(edm_generate)

SOLVERS = {
    "euler": dict(fn="euler_sampler", schedule_type="polynomial", schedule_rho=7, nfe_per_step=1),
    "ipndm": dict(fn="ipndm_sampler", schedule_type="polynomial", schedule_rho=7, nfe_per_step=1, max_order=4),
    "dpmpp3m": dict(fn="dpm_pp_sampler", schedule_type="logsnr", schedule_rho=7, nfe_per_step=1, max_order=3, predict_x0=True, lower_order_final=True),
    "dpmpp2m": dict(fn="dpm_pp_sampler", schedule_type="logsnr", schedule_rho=7, nfe_per_step=1, max_order=2, predict_x0=True, lower_order_final=True),
    "unipc3": dict(fn="unipc_sampler", schedule_type="logsnr", schedule_rho=7, nfe_per_step=1, max_order=3, predict_x0=True, lower_order_final=True, variant="bh2"),
    "deis3": dict(fn="deis_sampler", schedule_type="time_uniform", schedule_rho=2, nfe_per_step=1, max_order=3, deis_mode="tab"),
    "heun_ds": dict(fn="heun_sampler", schedule_type="polynomial", schedule_rho=7, nfe_per_step=2),
    "dpm2": dict(fn="dpm_2_sampler", schedule_type="polynomial", schedule_rho=7, nfe_per_step=2),
}


def load_net(device="cuda"):
    with open(NET_PKL, "rb") as f:
        net = pickle.load(f)["ema"].to(device).eval()
    net.sigma_min, net.sigma_max = SIGMA_MIN, SIGMA_MAX
    return net


def edm_sigmas(n, rho=7.0, device="cuda"):
    return solver_utils.get_schedule(n, SIGMA_MIN, SIGMA_MAX, device=device, schedule_type="polynomial", schedule_rho=rho)


def pf_ode_slope(net, x, sigma):
    return (x - net(x, sigma, class_labels=None)) / sigma


@torch.no_grad()
def edm_heun(net, latents, num_steps=18):
    return edm_generate.edm_sampler(net, latents, num_steps=num_steps, sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX, rho=7)


def diff_sampler(solver, nfe, afs=False):
    """Official diff-sampler solver at the given NFE (num_steps derived from the solver's NFE accounting)."""
    cfg = dict(SOLVERS[solver])
    fn = getattr(solvers, cfg.pop("fn"))
    per = cfg.pop("nfe_per_step")
    steps = nfe // per + (1 if afs else 0)
    if nfe % per:
        raise ValueError(f"{solver} needs NFE divisible by {per}")
    num_steps = steps + 1

    def sampler_fn(net, latents):
        t_steps = solver_utils.get_schedule(num_steps, SIGMA_MIN, SIGMA_MAX, device=latents.device, schedule_type=cfg["schedule_type"], schedule_rho=cfg["schedule_rho"], net=net)
        kw = dict(cfg, num_steps=num_steps, sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX, afs=afs, t_steps=t_steps)
        if solver == "deis3":
            kw["coeff_list"] = solver_utils.get_deis_coeff_list(t_steps, kw["max_order"], deis_mode=kw["deis_mode"])
        return fn(net, latents, class_labels=None, **kw)

    return sampler_fn


def describe(solver):
    cfg = SOLVERS[solver]
    return f"{cfg['schedule_type']}" + (f" rho {cfg['schedule_rho']}" if cfg["schedule_type"] != "logsnr" else "")


class StackedRandomGenerator:
    def __init__(self, device, seeds):
        self.generators = [torch.Generator(device).manual_seed(int(s) % (1 << 32)) for s in seeds]

    def randn(self, size, **kwargs):
        return torch.stack([torch.randn(size[1:], generator=g, **kwargs) for g in self.generators])


@torch.no_grad()
def gen(sampler_fn, net, seeds, batch=1000, device="cuda"):
    out = []
    for i in range(0, len(seeds), batch):
        rnd = StackedRandomGenerator(device, seeds[i:i + batch])
        x = rnd.randn([len(rnd.generators), 3, 32, 32], device=device)
        img = sampler_fn(net, x.to(torch.float32))
        out.append((img * 127.5 + 128).clip(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def fid(images, batch=500, device="cuda"):
    with open(INCEPTION_PKL, "rb") as f:
        det = pickle.load(f).to(device)
    mu = torch.zeros([2048], dtype=torch.float64, device=device)
    sigma = torch.zeros([2048, 2048], dtype=torch.float64, device=device)
    for i in range(0, len(images), batch):
        x = torch.from_numpy(images[i:i + batch]).permute(0, 3, 1, 2).to(device)
        f64 = det(x, return_features=True).to(torch.float64)
        mu += f64.sum(0)
        sigma += f64.T @ f64
    mu /= len(images)
    sigma = ((sigma - len(images) * torch.outer(mu, mu)) / (len(images) - 1)).cpu().numpy()
    mu = mu.cpu().numpy()
    ref = np.load(REF_NPZ)
    s, _ = scipy.linalg.sqrtm(sigma @ ref["sigma"], disp=False)
    return float(np.square(mu - ref["mu"]).sum() + np.trace(sigma + ref["sigma"] - 2 * np.real(s)))


def log_result(path, **fields):
    with open(path, "a") as f:
        f.write(json.dumps(fields) + "\n")
