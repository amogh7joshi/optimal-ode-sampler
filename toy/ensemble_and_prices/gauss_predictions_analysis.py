"""Directive O3 readout: CSVs and one figure per item (called by gauss_predictions.py analyse)."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

import plots  # noqa: F401  (figure style)
from gauss_predictions import RELAX, Target
from plots import AQUA, BLUE, INK2, MAGENTA, ORANGE, YELLOW, plt
from prices import SATURATED
from prices_analysis import CO_OPTIMAL, prices_at, write
from solver import SIGMA_0

GREEN = "#008a17"
STYLE = dict(endpoint=("Free endpoint", BLUE, "o"), placement=("First-call placement", ORANGE, "s"), analytic_first=("Analytic first step", GREEN, "P"),
             first_sum=("Free first-row sum", AQUA, "^"), all_sums=("Free row sums", YELLOW, "D"), full_linear=("Full linear rule", MAGENTA, "v"))
KIND = dict(endpoint="position", placement="position", analytic_first="position", first_sum="weight", all_sums="weight", full_linear="weight")
COSTS = dict(paired=("Paired MSE", BLUE), w2=("Squared W2", ORANGE), mmd=("MMD²", AQUA))
HIGH = 0.9  # the high-variance subspace holds this share of the data variance
NFES = range(2, 9)


def problem(cost, n, space, target):
    return Target(64, cost, n, space, target)


def evaluate(run):
    """Per-direction output of a solution and its losses against teacher and data."""
    P = problem("w2", run["nfe"], run["space"], "teacher")
    th = torch.tensor(run["theta"])
    dm, g = P.moments(th)
    lam, v, T = P.lam, g ** 2, P.var.sqrt()
    res = (dm - P.shift) ** 2 + (g - T) ** 2  # E |x - teacher|^2 per direction, same noise
    p = P.fam.unpack(th)
    order = torch.argsort(lam, descending=True)
    k = int((torch.cumsum(lam[order], 0) < HIGH * lam.sum()).sum()) + 1
    H = order[:k]
    return dict(lam=lam, ratio=v / lam, residual=res, gain_ratio=g / T, paired=float(res.sum()), w2_teacher=float(P.cost(th)),
                w2_data=float(problem("w2", run["nfe"], run["space"], "data").cost(th)), total=float(v.sum() / lam.sum()),
                coverage=float(torch.minimum(v, lam).sum() / lam.sum()), coverage_mean=float((v / lam).clamp(max=1).mean()),
                concentration=float(v[H].sum() / v.sum()), concentration_data=float(lam[H].sum() / lam.sum()), k_high=k, negative=int((g < 0).sum()),
                sigma_N=float(p["sigma"][-1]), tau0=float(p["tau0"]), c=float(p["c"]))


def rank(x, y):
    r = lambda a: [float(f"{t:.3g}") for t in a]  # noqa: E731
    x, y = r(x), r(y)
    return float(spearmanr(x, y)[0]) if len(set(x)) > 1 and len(set(y)) > 1 else float("nan")


def main(out: Path):
    runs = defaultdict(list)
    for line in open(out / "o3_runs.jsonl"):
        r = json.loads(line)
        r["converged"], r["tight"] = r["grad"] < 1e-10, r["rel_decrement"] < 1e-6 or r["cost"] < SATURATED
        runs[r["target"], r["cost_name"], r["nfe"], r["space"]].append(r)
    best = {k: min(v, key=lambda r: r["cost"]) for k, v in runs.items()}
    # the analytic first step may only lower the level: where the best solution has tau > sigma_0, take the best restart with tau <= sigma_0, or the base (tau = sigma_0)
    raised = []
    for k in list(best):
        if k[3] == "analytic_first" and best[k]["theta"][-1] > 0:
            at_base = dict(best[(*k[:3], "base")], space="analytic_first", theta=best[(*k[:3], "base")]["theta"] + [0.0])
            raised.append(dict(target=k[0], nfe=k[2], unconstrained_cost=best[k]["cost"], unconstrained_tau=SIGMA_0 * float(np.exp(best[k]["theta"][-1])), base_cost=at_base["cost"]))
            best[k] = min([r for r in runs[k] if r["theta"][-1] <= 0] + [at_base], key=lambda r: r["cost"])
    write(out / "analytic_first_step_unconstrained.csv", raised or [dict(none="")])
    ev = {k: evaluate(b) for k, b in best.items()}
    base_of = lambda k: best[(*k[:3], "base")]["cost"]  # noqa: E731
    write(out / "restarts.csv", [{a: b for a, b in r.items() if a != "theta"} for v in runs.values() for r in v])
    opt = [dict(target=k[0], cost=k[1], nfe=k[2], space=k[3], best=b["cost"], median=float(np.median([r["cost"] for r in runs[k]])), worst=max(r["cost"] for r in runs[k]),
                at_best=sum(r["cost"] <= b["cost"] * (1 + CO_OPTIMAL) for r in runs[k]), restarts=len(runs[k]), grad=b["grad"], rel_decrement=b["rel_decrement"],
                converged=b["converged"], tight=b["tight"], near_bound=b["near_bound"], violation=b["cost"] > base_of(k) * (1 + 1e-8),
                **{a: ev[k][a] for a in ("paired", "w2_teacher", "w2_data", "total", "coverage", "coverage_mean", "concentration", "negative", "sigma_N", "tau0", "c")})
           for k, b in sorted(best.items())]
    write(out / "optima.csv", opt)
    write(out / "not_converged.csv", [o for o in opt if not (o["converged"] and o["tight"]) or o["violation"] or o["near_bound"]])
    fails = {(o["target"], o["cost"], o["nfe"], o["space"]) for o in opt if o["violation"] or not o["tight"]}
    direction = [dict(target=k[0], cost=k[1], nfe=k[2], space=k[3], direction=i, eigenvalue=float(e["lam"][i]), variance_ratio=float(e["ratio"][i]),
                      paired_residual=float(e["residual"][i]), residual_over_variance=float(e["residual"][i] / e["lam"][i])) for k, e in sorted(ev.items()) for i in range(64)]
    write(out / "directions.csv", direction)

    # ---- item 1
    rows = []
    for n in (2, 3, 4, 6):
        for s in ("base", "endpoint"):
            for c in COSTS:
                e = ev["teacher", c, n, s]
                rel = (e["residual"] / e["lam"]).tolist()
                rows.append(dict(nfe=n, endpoint="free" if s == "endpoint" else "fixed", cost=c, sigma_N=e["sigma_N"], paired_loss=e["paired"], w2_teacher=e["w2_teacher"],
                                 w2_data=e["w2_data"], total_variance_ratio=e["total"], ratio_min=float(e["ratio"].min()), ratio_max=float(e["ratio"].max()),
                                 share_below_1=float((e["ratio"] < 1).double().mean()), mean_ratio=float(e["ratio"].mean()), negative_gains=e["negative"],
                                 rank_shrinkage_vs_residual=rank((1 - e["ratio"]).tolist(), rel)))
    write(out / "item1_hedging.csv", rows)
    fig, ax = plt.subplots(3, 4, figsize=(14, 9), sharex=True, layout="constrained")
    for j, n in enumerate((2, 3, 4, 6)):
        for i, s in enumerate(("base", "endpoint")):
            for z, (c, (name, col)) in enumerate(COSTS.items()):
                e = ev["teacher", c, n, s]
                ax[i, j].plot(e["lam"], 100 * (e["ratio"] - 1), color=col, lw=5 if c == "paired" else 2, alpha=0.45 if c == "paired" else 1, label=name)
                if c != "w2":
                    ax[2, j].plot(e["lam"], e["residual"] / e["lam"], color=col, lw=2, ls="-" if s == "base" else "--")
            ax[i, j].axhline(0, color="#999999", lw=1)
            ax[i, j].set_yscale("symlog", linthresh=max(1e-3, 10 ** np.floor(np.log10(100 * float((ev["teacher", "w2", n, "endpoint"]["ratio"] - 1).abs().max())))))
        ax[0, j].set(title=f"NFE {n}", xscale="log")
        ax[2, j].set(yscale="log", xlabel="Eigenvalue of Σ")
    for a, t in zip(ax[:, 0], ("Fixed endpoint\nVariance ratio − 1 (%)", "Free endpoint\nVariance ratio − 1 (%)", "Residual / variance\n(solid fixed, dashed free)")):
        a.set_ylabel(t)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.suptitle("Output variance over data variance per eigen-direction: paired (wide line) and W2 (thin line) coincide", fontsize=11)
    fig.savefig(out / "item1_hedging.png")
    plt.close(fig)

    # ---- item 2
    rows = []
    for target in ("teacher", "data"):
        for n in (3, 4):
            for s in ("base", *RELAX):
                e = ev[target, "w2", n, s]
                rows.append(dict(target=target, nfe=n, relaxation=s, kind=KIND.get(s, "base"), w2=best[target, "w2", n, s]["cost"], w2_gain=base_of((target, "w2", n)) - best[target, "w2", n, s]["cost"],
                                 **{a: e[a] for a in ("coverage", "coverage_mean", "concentration", "concentration_data", "total", "k_high", "tau0", "c", "sigma_N")},
                                 ratio_min=float(e["ratio"].min()), ratio_max=float(e["ratio"].max())))
    write(out / "item2_positions_weights.csv", rows)
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.4), layout="constrained")
    for i, n in enumerate((3, 4)):
        e = ev["teacher", "w2", n, "base"]
        ax[i, 0].plot(e["lam"], 100 * (e["ratio"] - 1), color=INK2, lw=2, label="Base")
        for z, (s, (name, col, mk)) in enumerate(STYLE.items()):
            e = ev["teacher", "w2", n, s]
            ax[i, 0].plot(e["lam"], 100 * (e["ratio"] - 1), color=col, lw=7 - z, alpha=0.8)
            for j, target in ((1, "teacher"), (2, "data")):
                b, r = ev[target, "w2", n, "base"], ev[target, "w2", n, s]
                x, y = 1e2 * (r["coverage"] - b["coverage"]), 1e2 * (r["concentration"] - b["concentration"])
                ax[i, j].scatter(x, y, s=190 - 26 * z, marker=mk, color=col, edgecolor="white", lw=0.8, label=name, zorder=3 + z)
        ax[i, 0].set(xscale="log", ylabel=f"NFE {n}\nVariance ratio − 1 (%)", title="Per direction (teacher target)" if i == 0 else "")
        for j, t in ((1, "teacher"), (2, "data")):
            ax[i, j].axhline(0, color="#999999", lw=1), ax[i, j].axvline(0, color="#999999", lw=1)
            ax[i, j].set(title=f"Change from base, {t} target" if i == 0 else "", ylabel="Concentration (points)")
    ax[1, 0].set_xlabel("Eigenvalue of Σ"), ax[1, 1].set_xlabel("Coverage (points)"), ax[1, 2].set_xlabel("Coverage (points)")
    fig.legend(*ax[0, 1].get_legend_handles_labels(), loc="outside lower center", ncols=6)
    fig.savefig(out / "item2_positions_weights.png")
    plt.close(fig)

    # ---- item 3
    rows = []
    for target in ("data", "teacher"):
        for n in (2, 3, 4):
            b, o, t = (best[target, "w2", n, s] for s in ("base", "placement", "placement_analytic"))
            P = problem("w2", n, "placement", target)
            th = torch.tensor(o["theta"])
            th[P.fam.block["c"]] = th[P.fam.block["tau"]]  # keep everything, set c = tau_0 / sigma_0
            eo, et, ea = (ev[target, "w2", n, s] for s in ("placement", "placement_analytic", "analytic_first"))
            rows.append(dict(target=target, nfe=n, base=b["cost"], optimum=o["cost"], tau0=eo["tau0"], c=eo["c"], c_rule_at_tau0=eo["tau0"] / SIGMA_0, rule_retrained=t["cost"], tau0_rule=et["tau0"],
                             rule_swapped_in=float(P.cost(th)), cost_of_rule=t["cost"] - o["cost"], cost_of_rule_share_of_base=(t["cost"] - o["cost"]) / b["cost"],
                             free_endpoint_gain=b["cost"] - best[target, "w2", n, "endpoint"]["cost"], analytic_first_step=best[target, "w2", n, "analytic_first"]["cost"], tau_first_step=ea["tau0"]))
    write(out / "item3_first_step.csv", rows)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
    bars = [("base", "Base", "#9a9a9a"), ("rule_swapped_in", "Rule swapped into the optimum", YELLOW), ("rule_retrained", "Analytic rule, rest retrained", AQUA), ("analytic_first_step", "Analytic first step, then N calls", GREEN), ("optimum", "Optimal first call", ORANGE)]
    for a, target in zip(ax, ("data", "teacher")):
        R = [r for r in rows if r["target"] == target]
        for q, (k, name, col) in enumerate(bars):
            a.bar(np.arange(3) + 0.16 * (q - 2), [r[k] for r in R], 0.145, color=col, label=name)
        a.set(yscale="log", xticks=range(3), xticklabels=[2, 3, 4], xlabel="NFE", title=f"W2 to the {target}")
        a.grid(axis="x", visible=False)
    ax[0].set_ylabel("Squared W2")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.savefig(out / "item3_first_step.png")
    plt.close(fig)

    # ---- item 4
    rows = []
    for target in ("data", "teacher"):
        for n in NFES:
            J, J1 = best[target, "w2", n, "base"]["cost"], best[target, "w2", n + 1, "base"]["cost"]
            for s in RELAX:
                g = J - best[target, "w2", n, s]["cost"]
                rows.append(dict(target=target, nfe=n, relaxation=s, base=J, base_next=J1, gain=g, gain_share=g / J, gain_extra_call=J - J1, exchange_rate=g / (J - J1) if J > J1 else float("nan"),
                                 reliable=not ({(target, "w2", n, s), (target, "w2", n, "base"), (target, "w2", n + 1, "base")} & fails), tau0=ev[target, "w2", n, s]["tau0"]))
    write(out / "item4_returns.csv", rows)
    fig, ax = plt.subplots(2, 2, figsize=(11, 8), sharex=True, layout="constrained")
    for j, target in enumerate(("data", "teacher")):
        for q, (s, (name, col, mk)) in enumerate(STYLE.items()):
            R = [r for r in rows if r["target"] == target and r["relaxation"] == s and r["reliable"] and r["gain"] > 0]
            for i, k in enumerate(("gain", "exchange_rate")):
                ax[i, j].plot([r["nfe"] + 0.07 * (q - 2.5) for r in R], [r[k] for r in R], color=col, marker=mk, ms=7, lw=2, mec="white", mew=0.8, label=name)
        R = [r for r in rows if r["target"] == target and r["relaxation"] == "endpoint" and r["reliable"]]
        ax[0, j].plot([r["nfe"] for r in R], [r["gain_extra_call"] for r in R], color="#222222", lw=1.5, ls=":", label="One extra call")
        ax[1, j].axhline(1, color="#222222", lw=1.5, ls=":")
        ax[0, j].set(yscale="log", title=f"W2 to the {target}"), ax[1, j].set(yscale="log", xlabel="NFE")
    ax[0, 0].set_ylabel("Squared W2 gained"), ax[1, 0].set_ylabel("Gain / gain of one extra call")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    fig.savefig(out / "item4_returns.png")
    plt.close(fig)

    # ---- item 5
    make = lambda d, cost, n, s, target: Target(d, cost, n, s, target)  # noqa: E731
    rows = []
    for target in ("data", "teacher"):
        for n in NFES:
            B = best[target, "w2", n, "base"]
            m, th0 = len(B["theta"]), torch.tensor(B["theta"])
            co = [torch.tensor(r["theta"]) for r in runs[target, "w2", n, "base"] if r["cost"] <= B["cost"] * (1 + CO_OPTIMAL)]
            for s in RELAX:
                R = best[target, "w2", n, s]
                p, th = prices_at(target, 64, "w2", n, s, th0, make), torch.tensor(R["theta"])
                cr = [torch.tensor(r["theta"])[:m] for r in runs[target, "w2", n, s] if r["cost"] <= R["cost"] * (1 + CO_OPTIMAL)]
                lv = lambda t: t[: n - 1].sort()[0]  # noqa: E731
                e = ev[target, "w2", n, s]
                rows.append(dict(target=target, nfe=n, relaxation=s, base=B["cost"], realized=B["cost"] - R["cost"], first=p["first"], frozen=p["frozen"], value=p["value"], gauss=p["gauss"],
                                 moved_shared=float(min((a - b).norm() for a in cr for b in co)), moved_levels=float((lv(th) - lv(th0)).norm()), moved_freed=float(th[m:].norm()),
                                 sigma_N=e["sigma_N"], tau0=e["tau0"], c=e["c"], reliable=not ({(target, "w2", n, s), (target, "w2", n, "base")} & fails), shared_grad=p["shared_grad"]))
    write(out / "item5_prices.csv", rows)
    ok = [r for r in rows if r["reliable"] and r["realized"] > 1e-6 * r["base"]]
    names = dict(first="First order, 1% move", frozen="Frozen", value="Value", gauss="Gauss-Newton")
    miss = lambda r, k: np.log10(max(r[k], 1e-300) / r["realized"])  # noqa: E731
    def within(q, k, d):
        """Mean over NFE of the rank correlation inside one NFE (removes the common trend of error and distance with NFE)."""
        v = [rank([abs(miss(r, k)) for r in q if r["nfe"] == n], [r[d] for r in q if r["nfe"] == n]) for n in NFES if sum(r["nfe"] == n for r in q) > 3]
        return float(np.nanmean(v))
    stats = [dict(target=t, prediction=k, n=len(q), median_abs_log10_error=float(np.median([abs(miss(r, k)) for r in q])), within_2x=float(np.mean([abs(miss(r, k)) < np.log10(2) for r in q])),
                  **{f"rank_error_vs_{d}": rank([abs(miss(r, k)) for r in q], [r[d] for r in q]) for d in ("moved_shared", "moved_levels", "moved_freed")},
                  **{f"same_nfe_rank_error_vs_{d}": within(q, k, d) for d in ("moved_shared", "moved_levels", "moved_freed")},
                  rank_prediction_vs_realized=float(np.nanmean([rank([r[k] for r in q if r["nfe"] == n], [r["realized"] for r in q if r["nfe"] == n]) for n in NFES if sum(r["nfe"] == n for r in q) > 3] or [np.nan])))
             for t in ("data", "teacher") for q in [[r for r in ok if r["target"] == t]] for k in names]
    write(out / "item5_error_vs_distance.csv", stats)
    fig, ax = plt.subplots(2, 4, figsize=(15, 7.4), sharex=True, layout="constrained")
    for i, t in enumerate(("data", "teacher")):
        for j, (k, title) in enumerate(names.items()):
            a = ax[i, j]
            for r in ok:
                if r["target"] == t:
                    a.scatter(r["moved_shared"], miss(r, k), s=40, color=STYLE[r["relaxation"]][1], marker=STYLE[r["relaxation"]][2], edgecolor="white", lw=0.7)
                    a.annotate(str(r["nfe"]), (r["moved_shared"], miss(r, k)), xytext=(4, 2), textcoords="offset points", fontsize=7, color=INK2)
            a.axhline(0, color="#999999", lw=1)
            a.set(xscale="log", title=title if i == 0 else "", xlabel="Distance moved (shared controls)" if i else "")
        ax[i, 0].set_ylabel(f"W2 to the {t}\nlog10(predicted / realized)")
    fig.legend(handles=[plt.Line2D([], [], marker=m, color=c, ls="", ms=7, label=n) for n, c, m in STYLE.values()], loc="outside lower center", ncols=6)
    fig.savefig(out / "item5_error_vs_distance.png")
    plt.close(fig)
    print("solutions", len(opt), "listed", sum(1 for _ in open(out / "not_converged.csv")) - 1, "violations", [(o["target"], o["nfe"], o["space"]) for o in opt if o["violation"]])
