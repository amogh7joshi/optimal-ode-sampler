"""Collect diagnostics/*.json (scripts/operator_diagnostic.py) into figures and summary.json (run from anywhere).

python results/experiments/operator_relaxation/collect.py [RESULTS_DIR [SUBDIR]]   # default: main checkout folder, diagnostics_jackknife

Scale-free rate: r = sqrt(max(U, 0)) / J, the predicted relative decrease of J per unit step of the whole relaxation (U = certificate
of a family summed over all pairs, J = held-out cost of the same objective on the same noises). Two geometries, one figure each
(suffix): _state = per unit RMS change of the perturbed states (certificates_state; dense left out), _frobenius = per unit Frobenius
norm of the operator perturbation (certificates; favours low-rank operators). Seeds: mean, bars min..max.
  fig1_families.png   N 4 and 6: r per family, S4 / S2 / Euler start; own adjoint (MMD-trained with the MMD adjoint, MSE with MSE).
  fig2_nfe.png        S2 controls, N 3-8: r of chosen families and the beyond-scalar share 1 - U_scalar / U_dense.
  fig3_cross.png      N 4 S2: trained objective x adjoint objective; share of ring_mix energy per spatial-frequency radius, and
                      the share of each family (cross-evaluation of trajectory and distributional adjoints).
  fig4_pairs.png      N 4: beyond-scalar r per pair x_{k+1} <- source (which steps / sources carry the opportunity).
  fig5_validation.png held-out relative change of J along each family's descent direction vs the first-order prediction.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/operator_relaxation")
SUB = sys.argv[2] if len(sys.argv) > 2 else "diagnostics_jackknife"
GEO = {"state": "certificates_state", "frobenius": "certificates"}
FAMILIES = ["scalar", "channel_diag", "channel_mix", "conv3", "conv5", "conv7", "circulant_depthwise", "circulant", "band", "ring", "ring_mix",
            "spatial", "elementwise", "dense"]
SHOW = ["scalar", "channel_mix", "conv3", "ring_mix", "circulant", "elementwise", "dense"]
OBJ = {"mmd": "mmd", "latentmse": "mse"}
NAME = re.compile(r"sit_(\d+)steps_(?:(euler)|(mmd|latentmse)_(s2|s4)(?:_freeendpoint)?_seed(\d+))$")
COL = {"s4": "#1f77b4", "s2": "#ff7f0e", "euler": "#7f7f7f"}


def load() -> list[dict]:
    rows = []
    for f in sorted((D / SUB).glob("*.json")):
        m = NAME.match(f.stem)
        if not m:
            continue
        d = json.loads(f.read_text())
        n, euler, obj, space, seed = m.groups()
        rows.append(dict(file=f.stem, nfe=int(n), trained="euler" if euler else OBJ[obj], space="euler" if euler else space,
                         seed=None if euler else int(seed), d=d))
    return rows


def rate(d: dict, o: str, fam: str, geo: str = "state", part: str = "total") -> float:
    return float(np.sqrt(max(d[GEO[geo]][o][fam][part]["U"], 0.0)) / d["heldout"][o])


def U(d: dict, o: str, fam: str, geo: str, p: int | None = None) -> float:
    c = d[GEO[geo]][o][fam]
    return c["total"]["U"] if p is None else c["per_pair"][p]["U"]


def significant(d: dict, o: str, fam: str, geo: str) -> bool:
    """U above twice its delete-one-fold jackknife standard error (conservative under the null: ~1.4x in a synthetic check)."""
    t = d[GEO[geo]][o][fam]["total"]
    return t["U"] > 2 * t["U_se"]


def jackknife(P: np.ndarray, D: np.ndarray, n: int) -> tuple[float, float]:
    """(U, delete-one-fold jackknife SE) from fold pair sums P [K, K] and diagonal sums D [K] (equal folds; src stats())."""
    K = len(D)
    c = np.full(K, n / K)
    U = (P.sum() - D.sum()) / (n * (n - 1))
    nf = n - c
    Uf = (P.sum() - 2 * P.sum(1) + np.diag(P) - (D.sum() - D)) / (nf * (nf - 1))
    return float(U), float(np.sqrt((K - 1) / K * ((Uf - Uf.mean()) ** 2).sum()))


def beyond(d: dict, o: str, fam: str, geo: str = "state", part: str = "total") -> tuple[float, float]:
    """U(fam) - U(scalar) and its jackknife SE: the U-statistic of the complement coordinates (nested families, same metric)."""
    a, b = d[GEO[geo]][o][fam][part], d[GEO[geo]][o]["scalar"][part]
    return jackknife(np.asarray(a["fold_pair_sums"]) - np.asarray(b["fold_pair_sums"]), np.asarray(a["fold_diag_sums"]) - np.asarray(b["fold_diag_sums"]), d["n"])


def fams(geo: str, names=None) -> list[str]:
    names = names or FAMILIES
    return [f for f in names if not (geo == "state" and f == "dense")]


def top(geo: str) -> str:
    return "circulant" if geo == "state" else "dense"


def agg(vals: list[float]) -> tuple[float, float, float]:
    v = np.asarray(vals, float)
    return (float(v.mean()), float(v.min()), float(v.max())) if len(v) else (np.nan, np.nan, np.nan)


def select(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def fig1(rows, summary, geo):
    F = fams(geo)
    fig, axes = plt.subplots(2, 2, figsize=(15, 8), sharey="row")
    for i, n in enumerate((4, 6)):
        for j, trained in enumerate(("mmd", "mse")):
            ax = axes[i, j]
            groups = [("s4", select(rows, nfe=n, trained=trained, space="s4")), ("s2", select(rows, nfe=n, trained=trained, space="s2")),
                      ("euler", select(rows, nfe=n, space="euler"))]
            x = np.arange(len(F))
            for g, (label, rs) in enumerate(groups):
                if not rs:
                    continue
                m = [agg([rate(r["d"], trained, f, geo) for r in rs]) for f in F]
                mean = np.array([a[0] for a in m])
                err = np.array([[a[0] - a[1] for a in m], [a[2] - a[0] for a in m]])
                sig = [np.mean([significant(r["d"], trained, f, geo) for r in rs]) >= 0.5 for f in F]
                floor = 1e-3 * np.nanmax(mean) if np.nanmax(mean) > 0 else 1e-6
                for xi, mi, e0, e1, ok in zip(x, mean, err[0], err[1], sig):
                    ax.bar(xi + (g - 1) * 0.27, max(mi, floor), 0.27, yerr=[[min(e0, max(mi, floor) - floor)], [e1]], color=COL[label], capsize=2,
                           alpha=1.0 if ok else 0.3, hatch=None if ok else "//")
                ax.bar([], [], color=COL[label], label=f"{label} ({len(rs)})")
                summary.setdefault(f"fig1_{geo}", {})[f"N{n}_{trained}_{label}"] = {f: dict(rate=float(v), significant=bool(ok)) for f, v, ok in zip(F, mean, sig)}
            ax.set_yscale("log")
            ax.set_xticks(x, F, rotation=45, ha="right", fontsize=8)
            ax.set_title(f"N = {n}, trained on {trained}, {trained} adjoint")
            ax.set_ylabel("sqrt(U) / J")
            ax.legend(fontsize=8)
    unit = "unit RMS change of the perturbed states" if geo == "state" else "unit Frobenius norm of the operator step"
    fig.suptitle(f"Exp 1: relative decrease of J per {unit}, at the trained scalar solver (test[:1000]); faded/hatched: U < 2 SE in most seeds")
    fig.tight_layout()
    fig.savefig(D / f"fig1_families_{geo}.png", dpi=110)


def fig2(rows, summary, geo):
    F = fams(geo, ["scalar", "channel_mix", "conv3", "ring_mix", "circulant", "dense"])
    T = top(geo)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for j, trained in enumerate(("mmd", "mse")):
        ax, ax2 = axes[0, j], axes[1, j]
        nfes = sorted({r["nfe"] for r in select(rows, trained=trained, space="s2")})
        for f in F:
            m = [agg([rate(r["d"], trained, f, geo) for r in select(rows, nfe=n, trained=trained, space="s2")]) for n in nfes]
            ax.errorbar(nfes, [a[0] for a in m], yerr=[[a[0] - a[1] for a in m], [a[2] - a[0] for a in m]], marker="o", capsize=2, label=f)
            summary.setdefault(f"fig2_{geo}", {}).setdefault(trained, {})[f] = dict(zip(map(str, nfes), [a[0] for a in m]))
        eu = [rate(select(rows, nfe=n, space="euler")[0]["d"], trained, T, geo) if select(rows, nfe=n, space="euler") else np.nan for n in nfes]
        ax.plot(nfes, eu, "k--", label=f"{T}, Euler start")
        ax.set_yscale("log")
        ax.set_title(f"S2 trained on {trained}, {trained} adjoint")
        ax.set_xlabel("NFE")
        ax.set_ylabel("sqrt(U) / J")
        ax.legend(fontsize=8)
        for space in ("s2", "s4", "euler"):
            pts = []
            for n in sorted({r["nfe"] for r in rows}):
                rs = select(rows, nfe=n, trained=trained, space=space) if space != "euler" else select(rows, nfe=n, space="euler")
                if rs:
                    pts.append((n, agg([1 - max(U(r["d"], trained, "scalar", geo), 0) / U(r["d"], trained, T, geo) for r in rs])))
            if pts:
                ax2.errorbar([p[0] for p in pts], [p[1][0] for p in pts], yerr=[[p[1][0] - p[1][1] for p in pts], [p[1][2] - p[1][0] for p in pts]],
                             marker="o", capsize=2, color=COL[space], label=space)
                summary.setdefault(f"fig2_{geo}", {}).setdefault(f"beyond_scalar_share_{trained}", {})[space] = {str(n): a[0] for n, a in pts}
        ax2.set_ylim(-0.05, 1.05)
        ax2.set_xlabel("NFE")
        ax2.set_ylabel(f"beyond-scalar share 1 - U_scalar / U_{T}")
        ax2.legend(fontsize=8)
    fig.suptitle(f"Exp 2: dependence on the NFE budget ({geo} geometry)")
    fig.tight_layout()
    fig.savefig(D / f"fig2_nfe_{geo}.png", dpi=110)


def ring_profile(d: dict, o: str, geo: str) -> np.ndarray:
    if geo == "state":
        return np.sum(d["ring_profile_state"][o], 0)
    R = len(d["frequency"]["ring_size"])
    out = np.zeros(R)
    for entry in d["coordinates_small"][o]["ring_mix"]:
        out += np.asarray(entry["U"]).reshape(-1, R).sum(0)
    return out


def fig3(rows, summary, geo):
    T = top(geo)
    S = fams(geo, SHOW)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    styles = {("mmd", "mmd"): ("C0", "-"), ("mmd", "mse"): ("C0", ":"), ("mse", "mse"): ("C3", "-"), ("mse", "mmd"): ("C3", ":")}
    for (trained, adj), (c, ls) in styles.items():
        rs = select(rows, nfe=4, trained=trained, space="s2")
        if not rs:
            continue
        prof = np.mean([ring_profile(r["d"], adj, geo) / max(ring_profile(r["d"], adj, geo).sum(), 1e-300) for r in rs], 0)
        axes[0].plot(np.arange(len(prof)), prof, color=c, ls=ls, marker=".", label=f"trained {trained}, {adj} adjoint")
        share = [np.mean([U(r["d"], adj, f, geo) / U(r["d"], adj, T, geo) for r in rs]) for f in S]
        axes[1].plot(range(len(S)), share, color=c, ls=ls, marker="o", label=f"trained {trained}, {adj} adjoint")
        summary.setdefault(f"fig3_{geo}", {})[f"{trained}_trained_{adj}_adjoint"] = dict(ring_share=prof.tolist(), family_share=dict(zip(S, share)))
    eu = select(rows, nfe=4, space="euler")
    if eu:
        for adj, ls in (("mmd", "-"), ("mse", ":")):
            p = ring_profile(eu[0]["d"], adj, geo)
            axes[0].plot(p / p.sum(), color="k", ls=ls, alpha=0.5, label=f"Euler start, {adj} adjoint")
    axes[0].set_xlabel("spatial-frequency radius (cycles per 32-px latent)")
    axes[0].set_ylabel("share of ring_mix certificate")
    axes[0].set_title("N = 4, S2: where in frequency the descent lies")
    axes[0].legend(fontsize=7)
    axes[1].set_xticks(range(len(S)), S, rotation=30, ha="right")
    axes[1].set_yscale("log")
    axes[1].set_ylabel(f"U_family / U_{T}")
    axes[1].set_title(f"share of {T} descent captured")
    axes[1].legend(fontsize=7)
    for k, trained in enumerate(("mmd", "mse")):  # alignment of the MSE and MMD Frobenius descent directions (mean coordinates, all pairs)
        rs = select(rows, nfe=4, trained=trained, space="s2")
        if not rs:
            continue
        cos = []
        for f in ("channel_mix", "conv3", "ring_mix", "spatial"):
            vals = []
            for r in rs:
                a = np.concatenate([e["mean"] for e in r["d"]["coordinates_small"]["mse"][f]])
                b = np.concatenate([e["mean"] for e in r["d"]["coordinates_small"]["mmd"][f]])
                vals.append(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
            cos.append(np.mean(vals))
        axes[2].bar(np.arange(4) + 0.4 * k, cos, 0.4, label=f"trained {trained}")
        summary.setdefault("fig3_cos", {})[f"cos_mse_mmd_directions_{trained}_trained"] = dict(zip(("channel_mix", "conv3", "ring_mix", "spatial"), cos))
    axes[2].set_xticks(np.arange(4) + 0.2, ["channel_mix", "conv3", "ring_mix", "spatial"])
    axes[2].axhline(0, color="k", lw=0.5)
    axes[2].set_ylabel("cosine(MSE descent, MMD descent)")
    axes[2].set_title("do the two objectives ask for the same relaxation?")
    axes[2].legend(fontsize=8)
    fig.suptitle(f"Exp 3: trajectory (MSE) vs distributional (MMD) adjoints, cross-evaluated on both trained solvers ({geo} geometry)")
    fig.tight_layout()
    fig.savefig(D / f"fig3_cross_{geo}.png", dpi=110)


def fig4(rows, geo):
    cells = [(t, s) for t in ("mmd", "mse") for s in ("s4", "s2")]
    fig, axes = plt.subplots(1, len(cells), figsize=(4.2 * len(cells), 3.8))
    for ax, (trained, space) in zip(axes, cells):
        rs = select(rows, nfe=4, trained=trained, space=space)
        if not rs:
            ax.set_visible(False)
            continue
        pairs, N = rs[0]["d"]["pairs"], rs[0]["d"]["nfe"]
        M = np.full((N, N + 1), np.nan)
        for p, lab in enumerate(pairs):
            k, src = re.match(r"x(\d+)<-(x0|v\d+)", lab).groups()
            j = 0 if src == "x0" else int(src[1:]) + 1
            M[int(k) - 1, j] = np.mean([np.sqrt(max(U(r["d"], trained, "circulant", geo, p) - U(r["d"], trained, "scalar", geo, p), 0)) / r["d"]["heldout"][trained] for r in rs])
        im = ax.imshow(M, cmap="viridis")
        ax.set_xticks(range(N + 1), ["x0"] + [f"v{j}" for j in range(N)])
        ax.set_yticks(range(N), [f"x{k + 1}" for k in range(N)])
        ax.set_title(f"{trained}, {space}", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"N = 4: sqrt(U_circulant - U_scalar) / J per pair, state x_(k+1) <- source ({geo} geometry)")
    fig.tight_layout()
    fig.savefig(D / f"fig4_pairs_{geo}.png", dpi=110)


def fig6(rows, summary):
    """Beyond-scalar rate sqrt(max(U_F - U_scalar, 0)) / J (state geometry, own objective) per cell and family, z in the summary."""
    F = ["channel_mix", "conv3", "ring", "ring_mix", "circulant", "spatial", "elementwise"]
    cells = [(t, sp, n) for t in ("mse", "mmd") for sp in ("s4", "s2") for n in (3, 4, 5, 6, 8)]
    cells = [c for c in cells if select(rows, trained=c[0], space=c[1], nfe=c[2])] + [("euler", "euler", n) for n in (3, 4, 5, 6, 8) if select(rows, nfe=n, space="euler")]
    fig, axes = plt.subplots(1, 2, figsize=(16, 0.38 * len(cells) + 2), sharey=True)
    for ax, o in zip(axes, ("mse", "mmd")):
        Z, R, labels = [], [], []
        for t, sp, n in cells:
            rs = select(rows, nfe=n, space="euler") if sp == "euler" else select(rows, trained=t, space=sp, nfe=n)
            if t != "euler" and t != o:
                pass
            zs, rt = [], []
            for f in F:
                vals = [beyond(r["d"], o, f) for r in rs]
                zs.append(np.mean([u / se if se > 0 else 0 for u, se in vals]))
                rt.append(np.mean([np.sqrt(max(u, 0)) / r["d"]["heldout"][o] for (u, _), r in zip(vals, rs)]))
            Z.append(zs)
            R.append(rt)
            labels.append(f"{'euler' if sp == 'euler' else t + '-trained ' + sp} N{n} ({len(rs)})")
            summary.setdefault("beyond_scalar", {}).setdefault(o, {})[labels[-1]] = {f: dict(rate=r_, z_mean=z_) for f, r_, z_ in zip(F, rt, zs)}
        Z = np.array(Z)
        im = ax.imshow(np.clip(Z, -3, 10), cmap="RdBu_r", vmin=-10, vmax=10, aspect="auto")
        for i in range(len(cells)):
            for j in range(len(F)):
                ax.text(j, i, f"{R[i][j]:.2g}\nz{Z[i, j]:.1f}", ha="center", va="center", fontsize=6, color="k" if abs(Z[i, j]) < 6 else "w")
        ax.set_xticks(range(len(F)), F, rotation=30, ha="right")
        ax.set_yticks(range(len(cells)), labels, fontsize=7)
        ax.set_title(f"{o} adjoint: beyond-scalar rate (text) and mean z (colour)")
    fig.suptitle("Descent outside every scalar weight: sqrt(U_family - U_scalar) / J per unit RMS state change; z = (U_family - U_scalar) / jackknife SE (seed mean)")
    fig.tight_layout()
    fig.savefig(D / "fig6_beyond_scalar.png", dpi=110)


def fig5(rows, summary):
    vs = [r for r in rows if "validation" in r["d"]]
    if not vs:
        return
    fig, axes = plt.subplots(2, len(vs), figsize=(4.3 * len(vs), 8), squeeze=False)
    fams_ = sorted({x["family"] for r in vs for x in r["d"]["validation"]["runs"]}, key=lambda f: FAMILIES.index(f) if f in FAMILIES else 99)
    for c, r in enumerate(vs):
        ax, ax2 = axes[0, c], axes[1, c]
        for i, f in enumerate(fams_):
            for o, mk in (("mse", "o"), ("mmd", "s")):
                runs = sorted([x for x in r["d"]["validation"]["runs"] if x["family"] == f and x["objective"] == o], key=lambda x: x["fraction"])
                lab = f"{f} ({o} direction)" if c == 0 else None
                ax.plot([x["predicted_rel"]["unbiased"] for x in runs], [x["rel_change"][o] for x in runs], marker=mk, color=f"C{i}", label=lab, ms=4)
                ax2.plot([x.get("rms_sample_change", np.nan) for x in runs], [x["rel_change"][o] for x in runs], marker=mk, color=f"C{i}", label=lab, ms=4)
                summary.setdefault("fig5", {}).setdefault(r["file"], {})[f"{f}_{o}"] = [
                    dict(predicted=x["predicted_rel"]["unbiased"], own=x["rel_change"][o], other=x["rel_change"]["mse" if o == "mmd" else "mmd"],
                         rms_sample_change=x.get("rms_sample_change")) for x in runs]
        ax.plot([-0.25, 0.25], [-0.25, 0.25], "k:", lw=0.8)
        ax.axhline(0, color="k", lw=0.4)
        ax.set_title(r["file"].replace("_freeendpoint", "").replace("sit_", ""), fontsize=8)
        ax.set_xlabel("predicted relative change (first order)")
        ax.set_ylabel("measured, own objective (held-out)")
        ax2.axhline(0, color="k", lw=0.4)
        ax2.set_xscale("symlog", linthresh=1e-3)
        ax2.set_xlabel("RMS change of the samples")
        ax2.set_ylabel("measured relative change, own objective")
    axes[0][0].legend(fontsize=6, ncol=2)
    fig.suptitle("Exp 4: held-out change of J along each family's predicted descent (calib split of another seed; o = MSE, s = MMD direction)")
    fig.tight_layout()
    fig.savefig(D / "fig5_validation.png", dpi=110)


def main():
    rows = load()
    summary = dict(n_files=len(rows), files=[r["file"] for r in rows])
    summary["checks"] = {r["file"]: r["d"]["check_scalar_vs_coefficient_gradient_maxrel"] for r in rows}
    summary["own_space"] = {r["file"]: {o: dict(U=r["d"]["own_space"][o]["all"]["U"], naive=r["d"]["own_space"][o]["all"]["naive"],
                                                fold_cos=r["d"]["own_space"][o]["all"]["fold_cos"]) for o in ("mse", "mmd")} for r in rows}
    summary["own_space_significant"] = {r["file"]: {o: bool(r["d"]["own_space"][o]["all"]["U"] > 2 * r["d"]["own_space"][o]["all"]["U_se"]) for o in ("mse", "mmd")} for r in rows}
    summary["z_state"] = {r["file"]: {o: {f: r["d"]["certificates_state"][o][f]["total"]["z"] for f in fams("state", SHOW)} for o in ("mse", "mmd")} for r in rows}
    geos = [g for g in GEO if rows and all(GEO[g] in r["d"] for r in rows)]
    for geo in geos:
        summary[f"fold_cos_{geo}"] = {r["file"]: {o: {f: r["d"][GEO[geo]][o][f]["total"]["fold_cos"] for f in fams(geo, SHOW)} for o in ("mse", "mmd")} for r in rows}
        fig1(rows, summary, geo)
        fig2(rows, summary, geo)
        fig3(rows, summary, geo)
        fig4(rows, geo)
    fig5(rows, summary)
    if "state" in geos:
        fig6(rows, summary)
    (D / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{len(rows)} diagnostics ({SUB}) -> {D}; geometries {geos}")


if __name__ == "__main__":
    main()
