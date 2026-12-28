"""Write tableau controls (a, B) of the DSS solvers (official-recipe retrains and released coefficients) so scripts/evaluate.py scores them at any guidance.

DSS: x_{i+1} = x_i + dt_i * sum_j w_ij v_j, v_j = guided velocity at (x_j, t_j = sum_{i<j} dt_i), w_ij = C_ij (j<i), w_ii = 1 - sum_j C_ij.
The velocity is (clean - x) / (1 - t), so the sampler is linear in the noise and the clean outputs: read it off with the Tracer, as baselines.py does.
Run from the repo root: python results/experiments/cfg_baselines/step1/make_dss_controls.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
import tableau  # noqa: E402
from baselines import Tracer  # noqa: E402

EXP = ROOT / "results/experiments"
OUT = Path(__file__).resolve().parent / "controls"
A0 = 1e4  # LatentFlow.a0


def dss_tableau(dt: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, t = len(dt), np.concatenate([[0.0], np.cumsum(dt)])
    net, x, vs = Tracer(n), None, []
    x = net.noise
    for i in range(n):
        clean = net.clean(x / t[i] if i else A0 * x, (1 - t[i]) / t[i] if i else A0)
        vs.append((clean - x) / (1 - t[i]))
        w = [C[i, j] for j in range(i)] + [1.0 - C[i, :i].sum()]
        x = x + dt[i] * sum(wj * vj for wj, vj in zip(w, vs))
    rows = torch.stack([p.flatten() for p in net.points + [x]]).double().numpy()
    a = np.array(net.sigmas + [float(1 - t[-1])])  # noise coefficient of the final state (1e-4 for a released dt_sum of 0.9999)
    assert np.allclose(rows[:, 0], a, rtol=1e-5, atol=1e-7), "not a linear flow solver"
    return a, rows[:, 1:]


def write(name: str, model: str, dt, C, **meta) -> None:
    a, B = dss_tableau(np.asarray(dt, np.float64), np.tril(np.asarray(C, np.float64), -1))
    tableau.save(OUT / f"{name}.json", torch.tensor(a), torch.tensor(B), model=model, family="dss_tableau", nfe=len(dt), dt_sum=float(np.sum(dt)), **meta)
    print(name, "dt_sum", float(np.sum(dt)))


if __name__ == "__main__":
    for model, tag, ctl in (("sit", "sit", "sit_xl2/controlled/controls/dssgrid_sit_N{n}.json"), ("flowdcn", "fdcn", "flowdcn/controlled/controls/dssgrid_fdcn_N{n}.json")):
        for n in (3, 4, 5, 6):
            d = json.loads((EXP / ctl.format(n=n)).read_text())
            write(f"{model}_{n}steps_dss_official_seed0", model, d["dt"], d["C"], source=ctl.format(n=n), kind="official recipe retrain, trained at cfg 1.0")
    for n in (5, 6, 8):
        d = json.loads((EXP / f"flowdcn/controlled/controls/dss_fix_released_N{n}.json").read_text())
        write(f"flowdcn_{n}steps_dss_released", "flowdcn", d["dt"], d["C"], source=d["source"], kind="released FM_DATA (FlowDCN-B/2 search)")
        d = json.loads((EXP / "sit_xl2/dss/dss_sit_params.json").read_text())["solvers"][str(n)]
        write(f"sit_{n}steps_dss_released", "sit", d["dt"], d["C"], source="arXiv 2505.21114 App. J.1 printed SiT-XL/2 coefficients (sit_xl2/dss/dss_sit_params.json)", kind="released (paper-printed, 2-4 decimals)")
