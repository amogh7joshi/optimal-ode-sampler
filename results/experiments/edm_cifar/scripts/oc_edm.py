"""Optimal-control few-step solver for EDM (data-prediction Adams form), shared by design_edm.py and run_arms.py.
x_{k+1} = (s_{k+1}/s_k) x_k + (1 - s_{k+1}/s_k) sum_{j<=k} w_kj D_j,  w_kk = 1 - sum_{j<k} w_kj,  D_j = net(x_j, s_j).
log sigma goes from log 80 to log 0.002 in softmax(w) increments; C = strictly-lower-triangular history weights (ours3: last 2 previous D).
C = 0 is DDIM (= diff-sampler euler); C[i, i-1] = -1/(2 r_i) on the logSNR grid is DPM-Solver++(2M) without dynamic thresholding.
Optional xi (F1, decoupled evaluation time): D_j = net(x_j, s_j exp(xi_j)); xi = None (or 0) is exactly the ours3 rollout."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edm_common as ec  # noqa: E402

CONTROLS = ec.E / "controls"
REFS = ec.E / "refs"
LOG_MAX, LOG_MIN = math.log(ec.SIGMA_MAX), math.log(ec.SIGMA_MIN)
SPLIT_SEEDS = dict(calib=(1000000, 1000), val=(2000000, 256), test=(3000000, 1000), bank=(4000000, 2000))
TEACHER = "EDM Heun 500 steps (999 NFE), rho 7, sigma_N=0, float64 sampler (NVlabs/edm edm_sampler)"
TEACHER_NFE = 999


def mask(family, n, device="cuda"):
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            if family == "dss" or i - j == 1 or (family == "ours3" and i - j == 2):
                m[i, j] = 1.0
    return torch.tensor(m, dtype=torch.float32, device=device)


def sigmas_from_w(w):
    frac = torch.cumsum(torch.softmax(w, 0), 0)
    logs = torch.cat([torch.full((1,), LOG_MAX, dtype=w.dtype, device=w.device), LOG_MAX + frac * (LOG_MIN - LOG_MAX)])
    return logs.exp()


def denoise(net, x, s):
    return net(x, s, class_labels=None)


def rollout(net, latents, sig, C, grad=False, xi=None, trace=False):
    """latents are unit normal; returns x at sigma_N = 0.002 (same endpoint as diff-sampler euler); trace=True also returns the states x_j, evaluations D_j and evaluation sigmas."""
    x = latents * sig[0]
    ds, xs, se = [], [], []
    for i in range(len(sig) - 1):
        s = sig[i] if xi is None else sig[i] * xi[i].exp()
        ds.append(checkpoint(denoise, net, x, s, use_reentrant=False) if grad else denoise(net, x, s))
        if trace:
            xs.append(x)
            se.append(s)
        wts = torch.cat([C[i, :i], (1.0 - C[i, :i].sum()).view(1)])
        dhat = sum(wts[j] * ds[j] for j in range(i + 1))
        r = sig[i + 1] / sig[i]
        x = r * x + (1.0 - r) * dhat
    return (x, xs, ds, se) if trace else x


def init_params(init, n):
    """(w0, C0) numpy float64 for init in ddim | ddimlsnr | dpm2m | dpm3m | ctl:<control name>."""
    if init.startswith("ctl:"):
        p = json.load(open(CONTROLS / f"{init[4:]}.json"))
        assert p["n"] == n
        return np.log(np.array(p["dt"])), np.array(p["C"])
    c = np.zeros((n, n))
    if init == "ddim":
        logs = np.log(ec.edm_sigmas(n + 1, device="cpu").double().numpy())
    elif init in ("ddimlsnr", "dpm2m", "dpm3m"):
        logs = np.linspace(LOG_MAX, LOG_MIN, n + 1)
    else:
        raise ValueError(init)
    h = -np.diff(logs)
    if init == "dpm2m":
        for i in range(1, n - 1):
            c[i, i - 1] = -1.0 / (2.0 * h[i - 1] / h[i])
    if init == "dpm3m":
        c = dpm3m_weights(h, n)
    return np.log(h / h.sum()), c


def dpm3m_weights(h, n):
    """DPM-Solver++(3M) (Lu et al., multistep_dpm_solver_third_update, data prediction) as history weights; h = log-sigma steps.
    Step orders min(3, i+1), final step order 1 (as the dpm2m init); order 2 uses the 2M weight, order 3 rewrites phi_2 D1 - phi_3 D2 over (1 - r)."""
    c = np.zeros((n, n))
    for i in range(1, n - 1):
        if i == 1:
            c[i, 0] = -1.0 / (2.0 * h[0] / h[1])
            continue
        r0, r1 = h[i - 1] / h[i], h[i - 2] / h[i]
        phi1 = np.expm1(-h[i])
        phi2 = phi1 / h[i] + 1.0
        phi3 = phi2 / h[i] - 0.5
        d10, d11 = np.array([1.0, -1.0, 0.0]) / r0, np.array([0.0, 1.0, -1.0]) / r1
        d1, d2 = d10 + r0 / (r0 + r1) * (d10 - d11), (d10 - d11) / (r0 + r1)
        coef = (phi2 * d1 - phi3 * d2) / (-phi1)
        c[i, i - 1], c[i, i - 2] = coef[1], coef[2]
    return c


def init_xi(init, n):
    """F1 evaluation-time offsets: zeros, or the parent control's xi for ctl:<name>."""
    if init.startswith("ctl:"):
        p = json.load(open(CONTROLS / f"{init[4:]}.json"))
        if p.get("xi") is not None:
            return np.array(p["xi"])
    return np.zeros(n)


def seed_noise(seeds, device="cuda"):
    return ec.StackedRandomGenerator(device, seeds).randn([len(seeds), 3, 32, 32], device=device).float()


def load_control(name, device="cuda"):
    p = json.load(open(CONTROLS / f"{name}.json"))
    return p, torch.tensor(p["sigmas"], dtype=torch.float32, device=device), torch.tensor(p["C"], dtype=torch.float32, device=device)


def control_sampler(name, nfe):
    p, sig, C = load_control(name)
    assert p["n"] == nfe, f"{name} has n={p['n']}, arm asks {nfe}"
    xi = torch.tensor(p["xi"], dtype=torch.float32, device=sig.device) if p.get("xi") is not None else None
    return p, (lambda net, latents: rollout(net, latents, sig.to(latents.device), C.to(latents.device), xi=None if xi is None else xi.to(latents.device)))
