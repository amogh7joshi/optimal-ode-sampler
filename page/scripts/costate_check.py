"""Check the hand-derived costate recursion (Appendix A of the sampler page) against autograd on a toy field, float64."""
import json
import sys

import torch

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
D, N, M = 6, 7, 3
W, b = torch.randn(D, D) / D ** 0.5, torch.randn(D)


def field(x, tau):
    pre = x @ W.T + tau * b
    th = torch.tanh(pre)
    sech2 = 1 - th ** 2
    return th, sech2[:, :, None] * W[None], sech2 * b


def rollout(eps, h, c):
    tau, x, m = torch.zeros(()), eps, torch.zeros_like(eps)
    xs, us, taus = [], [], []
    for k in range(N):
        u, _, _ = field(x, tau)
        xs.append(x); us.append(u); taus.append(tau)
        x = x + h[k] * ((1 + c[k]) * u - c[k] * m)
        m, tau = u, tau + h[k]
    return x, xs, us, taus


def costate_grads(eps, target, h, c):
    xN, xs, us, taus = rollout(eps, h, c)
    lam = [None] * (N + 1)
    lam[N] = -(2 / M) * (xN - target)
    mu_next, nu_next = torch.zeros_like(eps), torch.zeros(M)
    gh, gc = torch.zeros(N), torch.zeros(N)
    for k in reversed(range(N)):
        u_prev = us[k - 1] if k > 0 else torch.zeros_like(eps)
        d = (1 + c[k]) * us[k] - c[k] * u_prev
        gh[k] = -((lam[k + 1] * d).sum() + nu_next.sum())
        gc[k] = -h[k] * (lam[k + 1] * (us[k] - u_prev)).sum()
        _, A, g = field(xs[k], taus[k])
        r = h[k] * (1 + c[k]) * lam[k + 1] + mu_next
        lam[k] = lam[k + 1] + torch.einsum('mij,mi->mj', A, r)
        nu_next = nu_next + (g * r).sum(1)
        mu_next = -h[k] * c[k] * lam[k + 1]
    return gh, gc


w = torch.randn(N, requires_grad=True)
c_free = (0.3 * torch.randn(N - 1)).requires_grad_(True)
eps, target = torch.randn(M, D), torch.randn(M, D)
h = torch.softmax(w, 0)
c = torch.cat([torch.zeros(1), c_free])
J = ((rollout(eps, h, c)[0] - target) ** 2).sum(1).mean()
h.retain_grad(); c.retain_grad()
J.backward()
gh, gc = costate_grads(eps, target, h.detach(), c.detach())
gw = h.detach() * (gh - (h.detach() * gh).sum())
rel = lambda a, b: float((a - b).abs().max() / b.abs().max())
out = {'dJ_dh': rel(gh, h.grad), 'dJ_dc': rel(gc[1:], c.grad[1:]), 'dJ_dw': rel(gw, w.grad), 'N': N, 'D': D, 'M': M}
json.dump(out, sys.stdout, indent=1)
