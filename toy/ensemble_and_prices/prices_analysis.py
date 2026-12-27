"""O2 readout: multipliers and second-order predictions at the base optimum, realized decreases, CSVs and figures (called by prices.py analyse).

Predicted decreases when a pin is loosened, all freed coordinates dimensionless and 0 at the pin (solver.py):
  first    : 0.01 |g_f|, g_f = gradient of the cost in the freed coordinates at the base optimum (the slope of the optimal cost: the shared
             gradient is 0 there), i.e. the first-order gain of a move of length 0.01
  frozen   : Newton step in the freed coordinates only, exact Hessian block H_ff, shared coordinates held
  value    : Newton step on the optimal cost: exact Schur complement H_ff - H_fs H_ss^+ H_sf (shared coordinates re-optimise)
  value_log: as value, with sigma_N, tau_0 and c moved in their logarithm instead of linearly (Newton steps depend on the coordinate)
  gauss    : same joint step with the Gauss-Newton Hessian 2 A'A; independent of which co-optimal base solution is used
Indefinite curvature: |eigenvalues| are used and the row is flagged.
On Gaussian data a base solver acts only through its gain, a rational function of lam with 2N - 2 free numbers, while it has (N-1)(N+2)/2
coordinates: for N >= 3 the base optimum is a set, not a point. H_ss^+ therefore keeps its 2N - 2 leading eigen-directions (d at most).
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.func import grad, hessian, jacfwd

from plots import price_figures
from prices import COSTS, DIMS, G_TOL, NFES, SATURATED, Problem
from solver import FREED, RELAXATIONS, SIGMA_0, SIGMA_MIN

PREDICTIONS = ("first", "frozen", "value", "value_log", "gauss")
CO_OPTIMAL = 1e-6  # restarts within this relative distance of the best cost


def scaled_eigh(H):
    D = H.diagonal().abs().clamp_min(1e-300).sqrt()
    e, V = torch.linalg.eigh(H / D[:, None] / D)
    return e, V / D[:, None]  # H^+ = V diag(1/e) V'


def half_newton(g, H, cut=1e-10):
    e, V = scaled_eigh(H)
    keep = e.abs() > cut * e.abs().max()
    return float(0.5 * ((V.T @ g)[keep] ** 2 / e[keep].abs()).sum()), bool((e[keep] < 0).any())


def prices_at(prior, d, cost, n, space, base_theta, problem=Problem):
    P = problem(d, cost, n, space, prior)
    m = P.fam.n_shared
    th = torch.cat([base_theta, torch.zeros(P.fam.size - m)])
    g, H = grad(P.cost)(th), hessian(P.cost)(th)
    gf, Hss, Hsf, Hff = g[m:], H[:m, :m], H[:m, m:], H[m:, m:]
    e, V = scaled_eigh(Hss)
    rank = min(2 * n - 2, d, m)
    keep = torch.zeros(m, dtype=bool)
    keep[-rank:] = True
    keep &= e > 1e-12 * e[-1]
    X = V[:, keep].T @ Hsf
    schur = X.T @ (X / e[keep][:, None])
    value_log, _ = half_newton(gf, Hff - schur)
    logs = torch.tensor([q in ("end", "tau", "c", "tau_rule", "tau_step") for q in P.fam.names[m:]])
    Hff = Hff - torch.diag(gf * logs)  # solver.py uses log(q / pin); d2J/d(q/pin)2 = J_ll - J_l at the pin
    frozen, bad_f = half_newton(gf, Hff)
    value, bad_v = half_newton(gf, Hff - schur)
    r, A = P.residual(th), jacfwd(P.residual)(th)
    U, s, _ = torch.linalg.svd(A / A.norm(dim=0).clamp_min(1e-300), full_matrices=False)
    gauss = float(((U[:, s > 1e-9 * s[0]].T @ r) ** 2).sum())
    out = dict(first=0.01 * float(gf.norm()), frozen=frozen, value=value, value_log=value_log, gauss=gauss, frozen_indefinite=bad_f, value_indefinite=bad_v,
               shared_grad=float(g[:m].norm()), multipliers={k: float(v) for k, v in zip(P.fam.names[m:], gf)})
    out["decrement_base"] = float(0.5 * ((V[:, keep].T @ g[:m]) ** 2 / e[keep]).sum())
    return out


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def sig4(x):  # differences below 3 significant digits count as ties
    return [float(f"{v:.3g}") for v in x]


def rho_of(x, y):
    x, y = sig4(x), sig4(y)
    return float(spearmanr(x, y)[0]) if len(set(x)) > 1 and len(set(y)) > 1 else float("nan")


def main(out: Path):
    torch.set_num_threads(4)
    runs = defaultdict(list)
    for line in open(out / "o2_runs.jsonl"):
        r = json.loads(line)
        r["converged"] = r["grad"] < G_TOL
        r["tight"] = r["rel_decrement"] < 1e-6 or r["cost"] < SATURATED
        runs[r["prior"], r["d"], r["cost_name"], r["nfe"], r["space"]].append(r)
    restarts = [{k: v for k, v in r.items() if k != "theta"} for rs in runs.values() for r in rs]
    write(out / "o2_restarts.csv", restarts)
    best = {k: min(v, key=lambda r: r["cost"]) for k, v in runs.items()}
    summary, table, corr, params = [], [], [], []
    for (prior, d, cost, n, space), b in sorted(best.items()):
        rs = runs[prior, d, cost, n, space]
        P = Problem(d, cost, n, space, prior)
        p = P.fam.unpack(torch.tensor(b["theta"]))
        summary.append(dict(prior=prior, d=d, cost=cost, nfe=n, space=space, best=b["cost"], worst=max(r["cost"] for r in rs), restarts=len(rs),
                            at_best=sum(r["cost"] <= b["cost"] * (1 + CO_OPTIMAL) or r["cost"] < SATURATED for r in rs), grad=b["grad"],
                            rel_decrement=b["rel_decrement"], converged=b["converged"], tight=b["tight"], saturated=b["cost"] < SATURATED,
                            sigma_N=float(p["sigma"][-1]), tau0=float(p["tau0"]), c=float(p["c"]), max_abs_theta=max(map(abs, b["theta"]))))
        params.append(dict(prior=prior, d=d, cost=cost, nfe=n, space=space, **dict(zip(P.fam.names, b["theta"]))))
    write(out / "o2_optima.csv", summary)
    write(out / "o2_parameters.csv", params)
    for prior in ("edm", "exact"):
        for d in DIMS:
            for cost in COSTS:
                for n in NFES:
                    key = (prior, d, cost, n)
                    B = best.get((*key, "base"))
                    if B is None or any((*key, s) not in best for s in RELAXATIONS):
                        print("missing", key)
                        continue
                    co = [torch.tensor(r["theta"]) for r in runs[(*key, "base")] if r["cost"] <= B["cost"] * (1 + CO_OPTIMAL) or r["cost"] < SATURATED]
                    m, th0, cell = len(B["theta"]), torch.tensor(B["theta"]), []
                    for s in RELAXATIONS:
                        R = best[(*key, s)]
                        th = torch.tensor(R["theta"])
                        main_p = prices_at(*key, s, th0)
                        others = [prices_at(*key, s, t) for t in co]
                        co_r = [torch.tensor(r["theta"])[:m] for r in runs[(*key, s)] if r["cost"] <= R["cost"] * (1 + CO_OPTIMAL) or r["cost"] < SATURATED]
                        lv = lambda t: t[: n - 1].sort()[0]  # noqa: E731
                        p = Problem(d, cost, n, s, prior).fam.unpack(th)
                        cell.append(dict(prior=prior, d=d, cost=cost, nfe=n, relaxation=s, base_cost=B["cost"], relaxed_cost=R["cost"],
                                         realized=B["cost"] - R["cost"], realized_rel=1 - R["cost"] / B["cost"] if B["cost"] > SATURATED else float("nan"),
                                         **{k: main_p[k] for k in PREDICTIONS},
                                         **{f"{k}_min": min(o[k] for o in others) for k in PREDICTIONS}, **{f"{k}_max": max(o[k] for o in others) for k in PREDICTIONS},
                                         frozen_indefinite=main_p["frozen_indefinite"], value_indefinite=main_p["value_indefinite"], shared_grad=main_p["shared_grad"],
                                         violation=R["cost"] > B["cost"] * (1 + 1e-8) + SATURATED, saturated=B["cost"] < SATURATED,
                                         move_shared=float((th[:m] - th0).norm()), move_shared_min=float(min((a - b).norm() for a in co_r for b in co)),
                                         move_levels=float((lv(th) - lv(th0)).norm()), sigma_N=float(p["sigma"][-1]), tau0=float(p["tau0"]), c=float(p["c"]),
                                         move_freed=float(th[m:].norm()), base_ok=B["converged"] and B["tight"], relaxed_ok=R["converged"] and R["tight"],
                                         multipliers=json.dumps(main_p["multipliers"])))
                    table += cell
                    if B["cost"] > SATURATED:
                        corr.append(dict(prior=prior, d=d, cost=cost, nfe=n, **{k: rho_of([c[k] for c in cell], [c["realized"] for c in cell]) for k in PREDICTIONS}))
    write(out / "o2_prices.csv", table)
    # pooled over relaxation x NFE, as shares of the base cost (removes the common trend of the cost with NFE)
    for prior in ("edm", "exact"):
        for d in DIMS:
            for cost in COSTS:
                t = [r for r in table if (r["prior"], r["d"], r["cost"]) == (prior, d, cost) and not r["saturated"] and r["realized_rel"] > 1e-6]
                if len(t) < 6:
                    continue
                share = lambda k: [r[k] / r["base_cost"] for r in t]  # noqa: E731
                miss = [abs(np.log10(max(r["value"], 1e-300) / r["realized"])) for r in t]
                miss_g = [abs(np.log10(max(r["gauss"], 1e-300) / r["realized"])) for r in t]
                corr.append(dict(prior=prior, d=d, cost=cost, nfe="pooled", **{k: rho_of(share(k), share("realized")) for k in PREDICTIONS},
                                 miss_vs_move_levels=rho_of(miss, [r["move_levels"] for r in t]), miss_vs_move_shared=rho_of(miss, [r["move_shared_min"] for r in t]),
                                 miss_vs_move_freed=rho_of(miss, [r["move_freed"] for r in t]),
                                 gauss_miss_vs_move_levels=rho_of(miss_g, [r["move_levels"] for r in t]), gauss_miss_vs_move_freed=rho_of(miss_g, [r["move_freed"] for r in t]), n=len(t)))
    write(out / "o2_spearman.csv", corr)
    small = {k: min((r for r in v if r["restart"] < 5), key=lambda r: r["cost"]) for k, v in runs.items()}
    print("5 restarts only, violations:", [(*k, small[k]["cost"] / small[(*k[:4], "base")]["cost"] - 1) for k in small
                                           if small[k]["cost"] > small[(*k[:4], "base")]["cost"] * (1 + 1e-8) + SATURATED])
    not_ok = [dict(r, reason=("gradient >= 1e-10; " if not r["converged"] else "") + ("remaining relative decrease >= 1e-6" if not r["tight"] else ""))
              for r in summary if not (r["converged"] and r["tight"])]
    write(out / "o2_not_converged.csv", not_ok or [dict(none="")])
    print("violations:", [(r["prior"], r["d"], r["cost"], r["nfe"], r["relaxation"], r["relaxed_cost"] / r["base_cost"] - 1) for r in table if r["violation"]])
    print("best solutions not converged:", len(not_ok), "of", len(summary))
    price_figures(table, out)
