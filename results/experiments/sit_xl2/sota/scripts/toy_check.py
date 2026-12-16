"""Network-free convention check: Gaussian data, exact velocity, diffusers solvers vs fine Euler."""
import torch
from diffusers import DPMSolverMultistepScheduler

S2 = 4.0


def u(x, t):
    return (t * S2 - (1 - t)) / (t * t * S2 + (1 - t) ** 2) * x


def euler(n0, n):
    x = n0.clone()
    for k in range(n):
        x = x + u(x, k / n) / n
    return x


torch.manual_seed(0)
n0 = torch.randn(64, 4, 8, 8).double()
ref = euler(n0, 20000)
for n in (10, 100):
    sc = DPMSolverMultistepScheduler(use_flow_sigmas=True, flow_shift=1.0, prediction_type='flow_prediction', algorithm_type='dpmsolver++',
                                     solver_order=2, final_sigmas_type='zero', lower_order_final=True)
    sc.set_timesteps(n, device='cpu')
    print(n, sc.sigmas[:3].tolist(), sc.sigmas[-3:].tolist(), sc.timesteps[:3].tolist())
    x = n0.float()
    for i, ts in enumerate(sc.timesteps):
        x = sc.step(-u(x, 1 - float(sc.sigmas[i])), ts, x).prev_sample
    print(n, 'dpm', float((x - ref.float()).pow(2).mean()), 'euler', float((euler(n0, n) - ref).pow(2).mean()))
