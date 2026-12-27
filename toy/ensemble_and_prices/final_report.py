"""Directive O4: closing readout of the Gaussian work from the O3 runs (no optimization).  python final_report.py O3_DIR OUT_DIR

identity.csv         paired MSE vs squared W2 to the teacher, as functions of the solver's coefficients: every O3 solution and random coefficients
exchange_rates.csv   absolute gain, gain of one extra call and their ratio; ratios whose denominator is below 1e-6 of the base cost are marked unreliable
endpoint.csv         learned sigma_N and endpoint gain by NFE
fig_a_*.png, fig_b_*.png
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from gauss_predictions import Target
from gauss_predictions_analysis import STYLE
from plots import BLUE, INK2, ORANGE, plt
from prices_analysis import write
from solver import SIGMA_0, start_grid

RATIO_FLOOR = 1e-6


def both(space, n, th):
    """(paired, W2^2, predicted difference 4 sigma_0^2 sum |g_i t_i| over directions of opposite sign, number of such directions)."""
    P, W = Target(64, "paired", n, space, "teacher"), Target(64, "w2", n, space, "teacher")
    g, T = P.moments(th)[1], P.var.sqrt()
    neg = g * T < 0
    return float(P.cost(th)), float(W.cost(th)), float(4 * (g * T).abs()[neg].sum()), int(neg.sum())


def identity(o3, out):
    rows = []
    for line in open(o3 / "o3_runs.jsonl"):
        r = json.loads(line)
        if r["target"] == "teacher" and r["nfe"] in (2, 3, 4, 6) and r["space"] in ("base", "endpoint"):
            p, w, d, k = both(r["space"], r["nfe"], torch.tensor(r["theta"]))
            rows.append(dict(kind="trained with " + r["cost_name"], nfe=r["nfe"], space=r["space"], restart=r["restart"], paired=p, w2=w, difference=p - w, predicted_difference=d, opposite_sign=k))
    g = torch.Generator().manual_seed(0)
    for n in (2, 3, 4, 6):
        for i in range(500):
            P = Target(64, "paired", n, "full_linear", "teacher")
            th = P.fam.euler(start_grid(n, i % 20)) + (0.3 if i % 2 else 1.0) * torch.randn(P.fam.size, generator=g)
            p, w, d, k = both("full_linear", n, th)
            rows.append(dict(kind="random coefficients", nfe=n, space="full_linear", restart=i, paired=p, w2=w, difference=p - w, predicted_difference=d, opposite_sign=k))
    for r in rows:
        r["relative_error"] = abs(r["difference"] - r["predicted_difference"]) / max(r["paired"], 1e-300)
    write(out / "identity.csv", rows)
    for kind in sorted({r["kind"] for r in rows}):
        for signs in ("same sign", "opposite sign"):
            q = [r for r in rows if r["kind"] == kind and (r["opposite_sign"] > 0) == (signs == "opposite sign")]
            if q:
                print(f"{kind}, {signs}: n {len(q)}, max relative error {max(r['relative_error'] for r in q):.2g}")


def matrix_check(o3):
    """Independent check in a random basis: E|x - x_T|^2 = tr[(A - B) C (A - B)'] + |mean gap|^2 against the Bures formula for W2^2 (no per-direction formula)."""
    from scipy.linalg import sqrtm
    Q = np.linalg.qr(np.random.default_rng(0).standard_normal((64, 64)))[0]
    worst = 0.0
    for line in open(o3 / "o3_runs.jsonl"):
        r = json.loads(line)
        if r["target"] == "teacher" and r["cost_name"] == "paired" and r["restart"] == 0:
            P = Target(64, "paired", r["nfe"], r["space"], "teacher")
            dm, g = P.moments(torch.tensor(r["theta"]))
            A, B = Q @ np.diag(g.numpy() / SIGMA_0) @ Q.T, Q @ np.diag(P.var.sqrt().numpy() / SIGMA_0) @ Q.T
            mean = float(((dm - P.shift) ** 2).sum())
            pair = SIGMA_0 ** 2 * np.trace((A - B) @ (A - B).T) + mean
            S, V = SIGMA_0 ** 2 * A @ A.T, SIGMA_0 ** 2 * B @ B.T
            h = np.real(sqrtm(S))
            worst = max(worst, abs(pair - (np.trace(S + V - 2 * np.real(sqrtm(h @ V @ h))) + mean)) / np.trace(V))
    print(f"matrix formulas, random basis: max |paired - W2^2| / total variance {worst:.2g}")


def exchange(o3, out):
    rows = []
    for r in csv.DictReader(open(o3 / "item4_returns.csv")):
        J, extra, gain = float(r["base"]), float(r["gain_extra_call"]), float(r["gain"])
        small = extra < RATIO_FLOOR * J
        rows.append(dict(target=r["target"], nfe=int(r["nfe"]), relaxation=r["relaxation"], base_cost=J, absolute_gain=gain, absolute_gain_extra_call=extra, ratio=gain / extra if extra > 0 else float("nan"),
                         denominator_over_base=extra / J, unreliable_small_denominator=small, unreliable_fit=r["reliable"] != "True"))
    write(out / "exchange_rates.csv", rows)
    print("small denominators:", sum(r["unreliable_small_denominator"] for r in rows), "smallest denominator / base", min(r["denominator_over_base"] for r in rows))


def fig_a(o3, out):
    R = [{k: (v if k in ("target", "relaxation", "reliable") else float(v)) for k, v in r.items()} for r in csv.DictReader(open(o3 / "item5_prices.csv"))]
    R = [r for r in R if r["reliable"] == "True" and r["realized"] > 1e-6 * r["base"]]
    write(out / "predicted_vs_realized.csv", R)
    cmap, norm = LinearSegmentedColormap.from_list("blue", ["#84b9f3", "#257de0", "#0e3d7e"]), LogNorm(0.1, 10)
    cols = [("first", "First order (first)"), ("value", "Second order, exact Hessian (value)"), ("gauss", "Second order, Gauss-Newton (gauss)")]
    fig, ax = plt.subplots(2, 3, figsize=(12.5, 8), layout="constrained")
    for i, t in enumerate(("data", "teacher")):
        q = [r for r in R if r["target"] == t]
        for j, (k, title) in enumerate(cols):
            a = ax[i, j]
            x, y = np.array([r[k] / r["base"] for r in q]), np.array([r["realized"] / r["base"] for r in q])
            lim = [min(x.min(), y.min()) / 10, max(x.max(), y.max()) * 10]
            a.plot(lim, lim, color="#999999", lw=1, zorder=1)
            for r, u, v in zip(q, x, y):
                a.scatter(u, v, s=52, marker=STYLE[r["relaxation"]][2], color=cmap(norm(max(r["moved_shared"], 0.1))), edgecolor="white", lw=0.7, zorder=3)
            a.set(xscale="log", yscale="log", xlim=(x.min() / 2, x.max() * 2), ylim=(y.min() / 2, y.max() * 2), title=title if i == 0 else "", xlabel="Predicted gain / base cost" if i else "")
        ax[i, 0].set_ylabel(f"W2 to the {t}\nRealized gain / base cost")
    fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, label="Distance the shared controls moved", extend="both", shrink=0.7)
    fig.legend(handles=[plt.Line2D([], [], marker=m, color="#555555", ls="", ms=7, label=n) for n, _, m in STYLE.values()], loc="outside lower center", ncols=6)
    fig.savefig(out / "fig_a_predicted_vs_realized.png")
    plt.close(fig)


def fig_b(o3, out):
    opt = {(r["target"], r["cost"], int(r["nfe"]), r["space"]): r for r in csv.DictReader(open(o3 / "optima.csv"))}
    ok = lambda r: r["tight"] == "True" and r["violation"] == "False"  # noqa: E731
    rows = []
    for (t, c, n, s), r in sorted(opt.items()):
        if s == "endpoint":
            b = opt[t, c, n, "base"]
            rows.append(dict(target=t, cost=c, nfe=n, sigma_N=float(r["sigma_N"]), base_cost=float(b["best"]), free_cost=float(r["best"]), absolute_gain=float(b["best"]) - float(r["best"]),
                             gain_over_base=1 - float(r["best"]) / float(b["best"]), restarts_at_best=int(r["at_best"]), fit_ok=ok(r) and ok(b)))
    write(out / "endpoint.csv", rows)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for t, col, mk, dx in (("data", ORANGE, "s", 0.04), ("teacher", BLUE, "o", -0.04)):
        q = [r for r in rows if r["target"] == t and r["cost"] == "w2" and r["fit_ok"]]
        for a, k, f in zip(ax, ("sigma_N", "absolute_gain", "gain_over_base"), (1, 1, 100)):
            a.plot([r["nfe"] + dx for r in q], [f * r[k] for r in q], color=col, marker=mk, lw=2, ms=7, mec="white", mew=0.8, label=f"W2 to the {t}")
    ax[0].axhline(0.002, color="#999999", lw=1.2, ls="--")
    ax[0].text(8, 0.00212, "fixed endpoint 0.002", ha="right", fontsize=8, color=INK2)
    ax[0].set(yscale="log", ylabel="Learned final noise level σ_N"), ax[1].set(yscale="log", ylabel="Squared W2 gained"), ax[2].set(ylabel="Gain (% of base cost)", ylim=(-3, 100))
    for a in ax:
        a.set(xlabel="NFE", xticks=range(2, 9), xlim=(1.7, 8.3))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    fig.savefig(out / "fig_b_endpoint.png")
    plt.close(fig)


if __name__ == "__main__":
    o3, out = Path(sys.argv[1]), Path(sys.argv[2])
    matrix_check(o3)
    for f in (identity, exchange, fig_a, fig_b):
        f(o3, out)
