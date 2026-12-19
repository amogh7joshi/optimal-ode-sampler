"""Does freeing the row sums add anything to S2 + AFS? The analytical output D_0 is about z / (2 a_0), i.e. zero, and its weights B[k, 0]
(k >= 2) are free in S2 + AFS, so the weights on the network outputs need not sum to anything. Test: move each trained
S2 + AFS + consistency control back onto the S2 + AFS constraint by changing column 0 only, B[k, 0] += (1 - a_k / a_0) - sum_j B[k, j],
and compare the samples of the two samplers (test noises): rms difference / rms sample, next to the same ratio between two seeds."""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import backbones  # noqa: E402
import shooting  # noqa: E402
import tableau  # noqa: E402
from provenance import stamp  # noqa: E402

E = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments")
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    m = ap.parse_args().model
    b, rows = backbones.load(m, fast=False), []
    d = b.split("test")
    rms = lambda v: float(v.double().square().mean().sqrt())  # noqa: E731
    with torch.no_grad():
        for n in (4, 6):
            xs = {}
            for s in (123, 124, 125):
                a, B, meta = tableau.load(E / f"converged_reruns/controls/{m}_{n}steps_mmd_s2_afs_consistency_seed{s}.json")
                assert torch.allclose(meta["s"], a[:-1])
                resid = 1 - a / a[0] - B.sum(1)
                B2 = B.clone()
                B2[1:, 0] += resid[1:]
                run = lambda W: torch.cat([shooting.generate(b, a, W, d["noise"][i:i + 8], d["label"][i:i + 8], afs=True) for i in range(0, 64, 8)])  # noqa: E731,B023
                x, x2 = run(B), run(B2)
                xs[s] = x
                rows.append(dict(model=m, nfe=n, seed=s, row_sum_freed=[round(-float(v), 4) for v in resid[1:]], constrained_row_sum_error=float((1 - a / a[0] - B2.sum(1))[1:].abs().max()),
                                 rel_rms_difference=rms(x - x2) / rms(x)))
                print(rows[-1], flush=True)
            rows.append(dict(model=m, nfe=n, seed="123 vs 124", rel_rms_difference=rms(xs[123] - xs[124]) / rms(xs[123])))
            print(rows[-1], flush=True)
    (E / f"afs_check/same_family_{m}.json").write_text(json.dumps(stamp(dict(rows=rows, definitions=__doc__)), indent=1))
