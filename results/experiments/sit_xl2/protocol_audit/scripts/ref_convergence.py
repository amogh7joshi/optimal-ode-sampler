"""Reference convergence: dopri5 at tol 1e-6 vs the stored 1e-5 references on the first 64 test noises."""
import json

import torch

from audit_common import OUT
from sit_common import ROOT, load_model, reference


def main():
    test = torch.load(f'{ROOT}/refs.pt')['test']
    fine, nfe = reference(load_model(), test['noise'][:64], test['y'][:64], 1e-6, 64)
    ref = test['ref'][:64]
    res = dict(tol_fine=1e-6, nfe=nfe, mse_1e5_vs_1e6=float((fine - ref).pow(2).mean()), ref_mean_sq=float(ref.pow(2).mean()))
    print(res, flush=True)
    json.dump(res, open(f'{OUT}/ref_convergence.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
