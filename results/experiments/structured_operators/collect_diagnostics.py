"""Stage 1 readout of Directive O (CPU): captured gradient of every basis against its floor and random control, per-band signs, the scalar and
a_i weights, cross-cost comparison; predictions P1-P3 and the gate exactly as fixed in predictions.md. Definitions: predictions.md, diagnose.py.
Writes stage1.json (everything), tracker/op_diag.csv and verdicts_stage1.json."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import structured_weights as sw  # noqa: E402
from provenance import stamp  # noqa: E402
from velocity_form import denoiser_to_velocity  # noqa: E402

E = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/structured_operators")
SOLVERS = {"sit_4steps_mmd_s2": ("sit", 4, "mmd"), "sit_4steps_latentmse_s2": ("sit", 4, "mse"), "sit_6steps_mmd_s2": ("sit", 6, "mmd"),
           "edm2_4steps_mmd_s2": ("edm2", 4, "mmd"), "edm2_6steps_mmd_s2": ("edm2", 6, "mmd")}
SEEDS, STRUCTURED = (123, 124, 125), sw.BASES


def estimate(pairs: np.ndarray) -> dict:
    """Mean and SE over the independent batch pairs."""
    return dict(value=float(pairs.mean()), se=float(pairs.std(ddof=1) / len(pairs) ** 0.5))


def ratio(a: np.ndarray, b: np.ndarray) -> dict:
    """mean a / mean b with its delete-one-pair jackknife SE."""
    n, loo = len(a), (a.sum() - a) / (b.sum() - b)
    return dict(value=float(a.mean() / b.mean()), se=float(((n - 1) / n * np.square(loo - loo.mean()).sum()) ** 0.5))


def cross(v: np.ndarray) -> np.ndarray:
    """[B, ...] batch means -> [B / 2] products of the two halves of every pair, summed over the rest."""
    return (v[0::2] * v[1::2]).reshape(len(v) // 2, -1).sum(1)


def pooled(P: np.ndarray) -> dict:
    """Mean of all off-diagonal batch pairs of P [B, B] (more precise than the 5 independent pairs), delete-one-batch jackknife SE."""
    n, off = len(P), P - np.diag(np.diag(P))
    loo = np.array([np.delete(np.delete(off, i, 0), i, 1).sum() / ((n - 1) * (n - 2)) for i in range(n)])
    return dict(value=float(off.sum() / (n * (n - 1))), se=float(((n - 1) / n * np.square(loo - loo.mean()).sum()) ** 0.5))


def floor_test(x: np.ndarray) -> dict:
    """C1: norm of the mean per-sample gradient against sqrt(sum of variances / n); x [n, P]."""
    x = x.reshape(len(x), -1)
    norm, floor = float(np.linalg.norm(x.mean(0))), float((x.var(0).sum() / len(x)) ** 0.5)
    return dict(norm=norm, floor=floor, ratio=norm / floor)


def grouped(cells: np.ndarray, basis: str, C: int) -> np.ndarray:
    """[..., C * 8] cells -> [..., M] projections of basis (scalar: one)."""
    g = np.zeros(C * sw.FINE, int) if basis == "scalar" else sw.grouping(basis, C).numpy().reshape(-1)
    return np.stack([cells[..., g == m].sum(-1) for m in range(g.max() + 1)], -1)


def trainable(meta: dict, W_grad: np.ndarray, control: dict) -> np.ndarray:
    """[B, M, free] gradient in S2Structured's free_B from [B, N, N, M] gradients of the velocity weights."""
    a, B = (torch.tensor(control["denoiser_form"][k], dtype=torch.float64) for k in ("a", "B"))
    n = B.shape[1]
    free = [(k, j) for k in range(n + 1) for j in range(n) if j <= k - 2]

    def weights(x):
        F = torch.zeros_like(B)
        for v, (k, j) in zip(x, free):
            F[k, j] = v
        sub = torch.ones(n + 1, n, dtype=torch.float64).tril(-1) - torch.ones(n + 1, n, dtype=torch.float64).tril(-2)
        return denoiser_to_velocity(a, F + sub * (1 - a / a[0] - F.sum(1))[:, None]).W
    J = torch.autograd.functional.jacobian(weights, torch.stack([B[k, j] for k, j in free])).numpy()  # [N, N, free]
    return np.einsum("bkjm,kjf->bmf", W_grad, J)


def solver(name: str, seed: int) -> dict:
    meta = json.loads((E / f"diagnostics/{name}_seed{seed}.json").read_text())
    data = np.load(E / f"diagnostics/{name}_seed{seed}.npz")
    control = json.loads(Path(meta["control"]).read_text())
    B, n, C = meta["batches"], meta["batch"], meta["shape"][0]
    ranks, pairs, N = np.array(meta["cell_ranks"]), [tuple(p) for p in meta["pairs"]], meta["nfe"]
    out = {}
    for o in meta["costs"]:
        cells, rand = data[f"{o}_cells"].astype(np.float64), data[f"{o}_random"].astype(np.float64)
        cells = cells.reshape(*cells.shape[:2], -1)
        power = data["power"].astype(np.float64).mean(0).reshape(N + 1, -1)  # [source, cells]
        power_r = data["power_random"].astype(np.float64).mean(0)  # [source, draws, cells]
        by_batch = lambda v: v.reshape(B, n, *v.shape[1:]).mean(1)  # noqa: E731
        J = float(data[f"{o}_J"].mean())
        row = dict(J=J, J_batches=data[f"{o}_J"].tolist(), own=dict(floor_test(data[f"{o}_own"]), cross=estimate(cross(by_batch(data[f"{o}_own"])))))
        for part, sel in (("b", [p for p, (_, j) in enumerate(pairs) if j > 0]), ("a", [p for p, (_, j) in enumerate(pairs) if j == 0])):
            src = [pairs[p][1] for p in sel]
            full = (data[f"{o}_gram"][sel].sum(0) / n ** 2)[range(0, B, 2), range(1, B, 2)]
            raw = floor_test(cells[:, sel].sum(-1))
            rec = dict(full=estimate(full), full_pooled=pooled(data[f"{o}_gram"][sel].sum(0) / n ** 2), scalar_weight_gradient=dict(raw, cross=estimate(cross(by_batch(cells[:, sel].sum(-1))))), bases={})
            for basis in ("scalar",) + STRUCTURED:
                r = grouped(ranks, basis, C)
                g, gr = grouped(cells[:, sel], basis, C) / r ** 0.5, grouped(rand[:, sel], basis, C) / r ** 0.5
                U, Ur = cross(by_batch(g)), np.stack([cross(by_batch(gr[:, :, d])) for d in range(gr.shape[2])], 1)
                w = (grouped(power, basis, C)[src] / r) ** 0.5  # state metric: divide by sqrt(E|P_m s|^2)
                wr = (grouped(power_r, basis, C)[src] / r) ** 0.5
                S, Sr = cross(by_batch(g) / w), np.stack([cross(by_batch(gr[:, :, d]) / wr[:, d]) for d in range(gr.shape[2])], 1)
                rec["bases"][basis] = dict(M=len(r), U=estimate(U), U_random=estimate(Ur.mean(1)), U_random_draws=Ur.mean(0).tolist(),
                                           excess=estimate(U - Ur.mean(1)), U_pooled=pooled(np.einsum("bpm,cpm->bc", by_batch(g), by_batch(g))), floor=floor_test(g), fraction=ratio(U, full), fraction_random=ratio(Ur.mean(1), full),
                                           fraction_excess=ratio(U - Ur.mean(1), full), U_state=estimate(S), U_state_random=estimate(Sr.mean(1)),
                                           state_excess=estimate(S - Sr.mean(1)), relative=dict(value=float(max(U.mean(), 0) ** 0.5 / J), se=float(U.std(ddof=1) / len(U) ** 0.5 / (2 * max(U.mean(), 1e-300) ** 0.5 * J))))
                if basis != "scalar":  # raw weight gradients g_ijm, their z over samples, cancellation in the scalar sum
                    q = g * r ** 0.5
                    m, z = q.mean(0), q.mean(0) / (q.std(0, ddof=1) / len(q) ** 0.5)
                    if part == "b":
                        Wg = np.zeros((B, N, N, len(r)))
                        for i, p in enumerate(sel):
                            Wg[:, pairs[p][0], pairs[p][1] - 1] = by_batch(q)[:, i]
                        h = trainable(meta, Wg, control)
                        rec["bases"][basis]["trainable_contrast"] = estimate(cross(h) - cross(h.sum(1)) / len(r))
                    rec["bases"][basis].update(weight_gradient=m.tolist(), weight_z=z.tolist(), pairs=[pairs[p] for p in sel],
                                               cancellation=(np.abs(m.sum(1)) / np.abs(m).sum(1)).tolist(),
                                               opposing=int(((z > 2).any(1) & (z < -2).any(1)).sum()))
            row[part] = rec
        out[o] = row
    return dict(out, meta={k: meta[k] for k in ("control", "trained_steps", "worst_scalar_mismatch", "seconds", "code_commit")})


def mean3(items: list[dict]) -> dict:
    """3-seed mean with SE = the mean of the seeds' SEs (predictions.md)."""
    return dict(value=float(np.mean([i["value"] for i in items])), se=float(np.mean([i["se"] for i in items])), seeds=[i["value"] for i in items])


def z(e: dict) -> float:
    return e["value"] / e["se"]


if __name__ == "__main__":
    res = {name: {s: solver(name, s) for s in SEEDS} for name in SOLVERS if (E / f"diagnostics/{name}_seed125.json").exists()}
    get = lambda name, o, part, basis, key: mean3([res[name][s][o][part]["bases"][basis][key] for s in SEEDS])  # noqa: E731
    rows = []
    for name, (model, nfe, trained) in SOLVERS.items():
        if name not in res:
            continue
        for o in [k for k in res[name][123] if k != "meta"]:
            for part in ("b", "a"):
                full = mean3([res[name][s][o][part]["full"] for s in SEEDS])
                pool = mean3([res[name][s][o][part]["full_pooled"] for s in SEEDS])
                for basis in ("scalar",) + STRUCTURED:
                    r = dict(model=model, nfe=nfe, trained_cost=trained, gradient_cost=o, weights=part, basis=basis, projections=res[name][123][o][part]["bases"][basis]["M"],
                             J=np.mean([res[name][s][o]["J"] for s in SEEDS]), full_gradient=full["value"], full_gradient_se=full["se"],
                             full_gradient_pooled=pool["value"], full_gradient_pooled_se=pool["se"], full_gradient_resolved="yes" if pool["value"] > 2 * pool["se"] else "no",
                             fraction_pooled=get(name, o, part, basis, "U_pooled")["value"] / pool["value"],
                             norm_over_floor=np.mean([res[name][s][o][part]["bases"][basis]["floor"]["ratio"] for s in SEEDS]))
                    for key in ("U", "U_random", "excess", "fraction", "fraction_random", "U_state", "U_state_random", "state_excess", "relative"):
                        e = get(name, o, part, basis, key)
                        r.update({key: e["value"], key + "_se": e["se"]})
                    e = get(name, o, part, basis, "excess")
                    r["excess_seeds"] = " ".join(f"{v:.3g}" for v in e["seeds"])
                    r["own_gradient_norm_over_floor"] = np.mean([res[name][s][o]["own"]["ratio"] for s in SEEDS])
                    if basis != "scalar":
                        r["weights_with_opposing_projections"] = np.mean([res[name][s][o][part]["bases"][basis]["opposing"] for s in SEEDS])
                        r["cancellation"] = np.mean([np.mean(res[name][s][o][part]["bases"][basis]["cancellation"]) for s in SEEDS])
                    rows.append(r)

    v = dict(P1={}, P2={}, P3={}, gate={})
    freq = ("frequency4", "frequency8")
    for name in [n for n in SOLVERS if n in res and SOLVERS[n][2] == "mmd"]:
        v["P1"][name] = {b: dict(z=z(e := get(name, "mmd", "b", b, "excess")), holds=z(e) > 2) for b in freq}
    for m in ("sit", "edm2"):
        if f"{m}_4steps_mmd_s2" in res and f"{m}_6steps_mmd_s2" in res:
            for key in ("U", "excess", "fraction"):
                for b in freq:
                    p, q = (get(f"{m}_{k}steps_mmd_s2", "mmd", "b", b, key) for k in (4, 6))
                    d = (p["value"] - q["value"]) / (p["se"] ** 2 + q["se"] ** 2) ** 0.5
                    v["P2"][f"{m} {b} {key}"] = dict(nfe4=p["value"], nfe6=q["value"], z=d, holds=d > 2)
    for name in ("sit_4steps_mmd_s2", "sit_4steps_latentmse_s2"):
        if name in res:
            for key in ("relative", "fraction"):
                for b in freq:
                    p, q = (get(name, o, "b", b, key) for o in ("mse", "mmd"))
                    d = (p["value"] - q["value"]) / (p["se"] ** 2 + q["se"] ** 2) ** 0.5
                    v["P3"][f"{name} {b} {key}"] = dict(mse=p["value"], mmd=q["value"], z=d, holds=d > 2)
    if "sit_4steps_mmd_s2" in res:
        for b in STRUCTURED:
            U, X = (get("sit_4steps_mmd_s2", "mmd", "b", b, k) for k in ("U", "excess"))
            naive = float(np.mean([res["sit_4steps_mmd_s2"][s]["mmd"]["b"]["bases"][b]["floor"]["ratio"] for s in SEEDS]))
            v["gate"][b] = dict(U=U, z_U=z(U), norm_over_floor=naive, excess=X, z_excess=z(X), passes=z(U) > 2 and naive > 1 and z(X) > 2 and min(X["seeds"]) > 0)
        passing = [b for b in STRUCTURED if v["gate"][b]["passes"]]
        v["stage2"] = bool(passing)
        if passing:
            best = max(passing, key=lambda b: v["gate"][b]["excess"]["value"])
            top = v["gate"][best]["excess"]
            near = [b for b in passing if v["gate"][b]["excess"]["value"] >= top["value"] - top["se"]]
            v["stage2_basis"] = min(near, key=lambda b: res["sit_4steps_mmd_s2"][123]["mmd"]["b"]["bases"][b]["M"])
    (E / "stage1.json").write_text(json.dumps(stamp(dict(results=res))))
    (E / "verdicts_stage1.json").write_text(json.dumps(stamp(v), indent=1))
    (E / "tracker").mkdir(exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(E / "tracker/op_diag.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        # no usable denominator where the full operator gradient is not resolved from zero: the fractions are left blank
        shown = [{k: "" if k.startswith("fraction") and r["full_gradient_resolved"] == "no" else x for k, x in r.items()} for r in rows]
        w.writerows({k: f"{x:.4g}" if isinstance(x, float) else x for k, x in r.items()} for r in shown)
    for r in rows:
        print(f"{r['model']:4s} N{r['nfe']} trained {r['trained_cost']} grad {r['gradient_cost']} {r['weights']} {r['basis']:18s} norm/floor {r['norm_over_floor']:5.1f} U {r['U']:.2e}±{r['U_se']:.0e} "
              f"rand {r['U_random']:.2e} excess z {r['excess'] / r['excess_se'] if r['excess_se'] else 0:+5.1f} frac {100 * r['fraction']:5.1f}±{100 * r['fraction_se']:.1f}% rand {100 * r['fraction_random']:5.1f}% "
              f"pooled {100 * r['fraction_pooled']:5.1f}% (full {r['full_gradient_pooled']:.1e}±{r['full_gradient_pooled_se']:.0e} {r['full_gradient_resolved']}) state {r['U_state']:.2e} rand {r['U_state_random']:.2e} z {r['state_excess'] / r['state_excess_se'] if r['state_excess_se'] else 0:+5.1f} own {r['own_gradient_norm_over_floor']:.1f}")
    print(json.dumps(v, indent=1, default=float))
