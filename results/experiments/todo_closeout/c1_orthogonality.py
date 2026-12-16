"""C1. Orthogonality of the paired-MSE and MMD gradients at each cost's optimum. SiT-XL/2 (CFG 1.375), NFE 4, S2 controls of the
CFG study (MMD and paired latent MSE; free endpoint = the main arms, fixed endpoint as extra rows), seeds 123-125. CPU only.

Input: the analyze_control.py measurements already on disk (results/experiments/cfg_ablation/analysis/g1.375_N4_<cost>_<endpoint>_s<seed>.json,
src/analysis.py: first 1000 test noises, fp32 nets with TF32 off, fp64 sums). There, cancellation[<objective>].all.mean is the
gradient dJ/dtheta of the held-out cost in the control's own free coordinates theta (log a_1..a_N, free_B below the
sub-diagonal; fixed endpoint drops log a_N), the mean of the per-sample gradients; .std is their per-coordinate sd.
Reported per control: g_mse = dJ_mse/dtheta, g_mmd = dJ_mmd/dtheta, their norms, cos(g_mse, g_mmd), each norm's sampling
floor se = sqrt(sum_coord sd^2 / n) (the norm a gradient of pure sampling noise would have; MMD per-sample gradients are batch
coupled, so its se is approximate), the relative gradient ||g|| / J (first-order relative change of J per unit move in theta),
and the random-direction reference E|cos| of two independent isotropic vectors in P dimensions (P = 10 free, 9 fixed).
Writes c1_orthogonality.json and c1_orthogonality.csv in the main checkout's results/experiments/todo_closeout/.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from provenance import stamp  # noqa: E402

MAIN = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
SRC = "results/experiments/cfg_ablation/analysis/g1.375_N4_{arm}_s{seed}.json"
OUT = MAIN / "results/experiments/todo_closeout"


def random_abs_cos(p: int, draws: int = 200000) -> float:
    g = np.random.default_rng(0).standard_normal((draws, 2, p))
    return float(np.mean(np.abs((g[:, 0] * g[:, 1]).sum(1)) / np.linalg.norm(g[:, 0], axis=1) / np.linalg.norm(g[:, 1], axis=1)))


def main():
    rows = []
    for arm, optimum in (("mmd_free", "MMD optimum"), ("mse_free", "paired-MSE optimum"), ("mmd_fixed", "MMD optimum"), ("mse_fixed", "paired-MSE optimum")):
        for seed in (123, 124, 125):
            src = SRC.format(arm=arm, seed=seed)
            d = json.loads((MAIN / src).read_text())
            c, n = d["cancellation"], d["n"]
            g = {k: np.array(c[k]["all"]["mean"]) for k in ("mse", "mmd")}
            se = {k: math.sqrt(float(np.sum(np.square(c[k]["all"]["std"]))) / n) for k in ("mse", "mmd")}
            J = {"mse": d["heldout"]["mse"], "mmd": d["heldout"]["mmd"]}
            norm = {k: float(np.linalg.norm(v)) for k, v in g.items()}
            rows.append(dict(optimum=optimum, cost=arm.split("_")[0], endpoint=arm.split("_")[1], seed=seed, P=len(g["mse"]),
                             J_mse=J["mse"], J_mmd=J["mmd"], norm_grad_mse=norm["mse"], norm_grad_mmd=norm["mmd"],
                             se_grad_mse=se["mse"], se_grad_mmd=se["mmd"], snr_grad_mse=norm["mse"] / se["mse"], snr_grad_mmd=norm["mmd"] / se["mmd"],
                             rel_grad_mse=norm["mse"] / J["mse"], rel_grad_mmd=norm["mmd"] / J["mmd"],
                             cos=float(g["mse"] @ g["mmd"] / (norm["mse"] * norm["mmd"])), sigma_N=d["control_forms"]["sigma_N"],
                             coordinates=c["coordinates"], grad_mse=g["mse"].tolist(), grad_mmd=g["mmd"].tolist(), source=src))
    ref = {p: random_abs_cos(p) for p in sorted({r["P"] for r in rows})}
    for r in rows:
        r["random_abs_cos"] = ref[r["P"]]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "c1_orthogonality.json").write_text(json.dumps(stamp(dict(rows=rows, plain_name="gradient orthogonality, SiT NFE 4",
                                                                     registry_row="none", definitions=__doc__)), indent=1))
    keys = [k for k in rows[0] if k not in ("coordinates", "grad_mse", "grad_mmd")]
    with open(OUT / "c1_orthogonality.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['optimum']:20s} {r['endpoint']:5s} s{r['seed']} |g_mse| {r['norm_grad_mse']:.3g} (se {r['se_grad_mse']:.2g}) "
              f"|g_mmd| {r['norm_grad_mmd']:.3g} (se {r['se_grad_mmd']:.2g}) cos {r['cos']:+.3f} rel_mse {r['rel_grad_mse']:.3g} rel_mmd {r['rel_grad_mmd']:.3g}")
    print("random |cos| reference:", ref)


if __name__ == "__main__":
    main()
