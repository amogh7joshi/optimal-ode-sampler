"""RBF-MMD cost shared by the SiT and FlowDCN designs: 3 Gaussians at 0.5/1/2 x the median pairwise distance of the bank, unbiased MMD^2 (same as edm2 tv_terms mmd_rbf)."""
import torch

SCALES = (0.5, 1.0, 2.0)


def rbf(a, b, sigmas):
    d2 = torch.cdist(a, b).pow(2)
    return sum(torch.exp(-d2 / (2 * s * s)) for s in sigmas)


def rbf_state(bank):
    bank = bank.float()
    d = torch.cdist(bank, bank)
    med = float(d[torch.triu(torch.ones_like(d, dtype=torch.bool), 1)].median())
    sigmas = [s * med for s in SCALES]
    return dict(bank=bank, sigmas=sigmas, kbb=rbf(bank, bank, sigmas))


def rbf_mmd2(f, st):
    f = f.float()
    kaa, kbb, kab = rbf(f, f, st['sigmas']), st['kbb'], rbf(f, st['bank'], st['sigmas'])
    n, m = len(kaa), len(kbb)
    return (kaa.sum() - kaa.diagonal().sum()) / (n * (n - 1)) + (kbb.sum() - kbb.diagonal().sum()) / (m * (m - 1)) - 2 * kab.mean()
