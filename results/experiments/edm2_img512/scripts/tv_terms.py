"""Terminal-cost variants for design_edm2.py: mmd_cls | sinkhorn | mmd_rbf | mmd_patch (features are L2-normalised DINOv2-B/14 outputs of VAE-decoded images)."""
import torch

import oc_edm2 as oc

TV_OBJECTIVES = ('mmd_cls', 'sinkhorn', 'mmd_rbf', 'mmd_patch', 'fd')
ALPHA = 0.5
RBF_SCALES = (0.5, 1.0, 2.0)
SINK_EPS_FRAC = 0.05
SINK_ITERS = 100


def mmd_from_kernels(kaa, kbb, kab):
    n, m = len(kaa), len(kbb)
    return (kaa.sum() - kaa.diagonal().sum()) / (n * (n - 1)) + (kbb.sum() - kbb.diagonal().sum()) / (m * (m - 1)) - 2 * kab.mean()


def cubic(a, b):
    return (a @ b.T / a.shape[1] + 1) ** 3


def class_weight(ya, yb):
    return ALPHA + (1 - ALPHA) * (ya[:, None] == yb[None, :]).float()


def rbf(a, b, sigmas):
    d2 = torch.cdist(a, b).pow(2)
    return sum(torch.exp(-d2 / (2 * s * s)) for s in sigmas)


def sq_cost(a, b):
    return torch.cdist(a, b).pow(2)


def sinkhorn_ot(cost, eps, iters=SINK_ITERS):
    """Entropic OT value (uniform marginals, log domain); potentials iterate without grad, one final differentiable update (envelope theorem)."""
    n, m = cost.shape
    la = -torch.log(torch.tensor(float(n), device=cost.device))
    lb = -torch.log(torch.tensor(float(m), device=cost.device))
    with torch.no_grad():
        f = torch.zeros(n, device=cost.device)
        g = torch.zeros(m, device=cost.device)
        for _ in range(iters):
            f = -eps * torch.logsumexp(lb + (g[None, :] - cost) / eps, dim=1)
            g = -eps * torch.logsumexp(la + (f[:, None] - cost) / eps, dim=0)
    f = -eps * torch.logsumexp(lb + (g[None, :] - cost) / eps, dim=1)
    g = -eps * torch.logsumexp(la + (f[:, None] - cost) / eps, dim=0)
    return f.mean() + g.mean()


def fd_loss(f, st):
    """Frechet distance to the bank Gaussian in float64; tr((S_b^1/2 S_f S_b^1/2)^1/2) = sum sqrt eig(Xc S_b Xc^T) with Xc the centred batch / sqrt(n-1)."""
    f = f.double()
    mu = f.mean(0)
    xc = (f - mu) / (len(f) - 1) ** 0.5
    eig = torch.linalg.eigvalsh(xc @ st['cov'] @ xc.T).clamp(min=1e-12)
    return (mu - st['mu']).pow(2).sum() + xc.pow(2).sum() + st['tr'] - 2 * eig.sqrt().sum()


def rbf_bank_loss(f, st, mem):
    """V6 RBF MMD^2 whose generated-side kernel mean pools the current batch with a detached FIFO bank of earlier generated features; value = pooled estimate, gradient = unbiased P-term form through the current batch only."""
    n = len(f)
    pool = torch.cat([f.detach()] + list(mem))
    k = rbf(f, pool, st['sigmas'])
    p = (k.sum() - k[:, :n].diagonal().sum()) / (n * (len(pool) - 1))
    m = len(st['kbb'])
    return 2 * p - p.detach() + (st['kbb'].sum() - st['kbb'].diagonal().sum()) / (m * (m - 1)) - 2 * rbf(f, st['bank'], st['sigmas']).mean()


def tv_state(obj, bank, bank_labels):
    """Fixed per-objective constants from the bank (cached bank-bank terms, median distance, eps)."""
    st = dict(bank=bank, labels=bank_labels)
    if obj == 'mmd_rbf':
        d = torch.cdist(bank, bank)
        st['sigmas'] = [s * float(d[torch.triu(torch.ones_like(d, dtype=torch.bool), 1)].median()) for s in RBF_SCALES]
        st['kbb'] = rbf(bank, bank, st['sigmas'])
    elif obj == 'sinkhorn':
        cbb = sq_cost(bank, bank)
        st['eps'] = SINK_EPS_FRAC * float(cbb[torch.triu(torch.ones_like(cbb, dtype=torch.bool), 1)].median())
        st['ot_bb'] = sinkhorn_ot(cbb, st['eps']).detach()
    elif obj == 'fd':
        b = bank.double()
        st.update(mu=b.mean(0), cov=torch.cov(b.T), tr=torch.cov(b.T).trace())
    elif obj == 'mmd_cls':
        st['kbb'] = cubic(bank, bank) * class_weight(bank_labels, bank_labels)
    return st


def tv_loss(obj, f, y, st):
    bank = st['bank']
    if obj == 'mmd_patch':
        return oc.mmd2(f, bank)
    if obj == 'fd':
        return fd_loss(f, st).float()
    if obj == 'mmd_cls':
        return mmd_from_kernels(cubic(f, f) * class_weight(y, y), st['kbb'], cubic(f, bank) * class_weight(y, st['labels']))
    if obj == 'mmd_rbf':
        return mmd_from_kernels(rbf(f, f, st['sigmas']), st['kbb'], rbf(f, bank, st['sigmas']))
    return sinkhorn_ot(sq_cost(f, bank), st['eps']) - 0.5 * sinkhorn_ot(sq_cost(f, f), st['eps']) - 0.5 * st['ot_bb']
