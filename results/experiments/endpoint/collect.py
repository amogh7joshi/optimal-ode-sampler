"""Build the endpoint-study deliverables from the outputs of submit.py (missing outputs are tolerated and marked).

python results/experiments/endpoint/collect.py        # writes rows.csv, rows.json, plot1..3 png, table_fid_diff.md, summary_signs.md next to this file
Rows: model, nfe, seed, variant (A1 free / A2 fixed), sigma_N, t_N, dJ/dt_N, dJ/dsigma_N (S2 direction; A1: at the learned endpoint from mmd/,
A2: at the conventional endpoint from sens/ n=256), heldout MMD (mmd/ n=1000 test), FID / FD-DINOv2 10k and 50k.
"""
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

E = Path(__file__).resolve().parent
MODELS, NFES, SEEDS, ARMS = ("sit", "edm2"), (3, 4, 5, 6, 8, 10, 16, 24, 32), (123, 124, 125), ("A1", "A2")
CONV = {"sit": 1e-5, "edm2": 0.002}
NAN = float("nan")
missing: list[str] = []


def load(path: Path):
    if path.exists():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            pass
    missing.append(str(path.relative_to(E)))
    return None


def get(d, *keys):
    for k in keys:
        if d is None or k not in d:
            return NAN
        d = d[k]
    return NAN if d is None else d


rows = []
for m in MODELS:
    for n in NFES:
        for s in SEEDS:
            for arm in ARMS:
                name = f"{m}_N{n}_s{s}_{arm}"
                ctl, mmd, sens = (load(E / "controls" / f"{name}.json"), load(E / "mmd" / f"{name}.json"),
                                  load(E / "sens" / f"{name}.json") if arm == "A2" else None)
                v10, f50 = load(E / "scores" / f"{name}_val10k.json"), (load(E / "scores" / f"{name}_50k.json") if n in (4, 6, 10) else None)
                sd = sens if sens is not None else mmd  # derivatives: A2 from sens (n=256), A1 from the mmd run (at the learned endpoint)
                sigma = get(sd, "sigma_N")
                if math.isnan(sigma):
                    sigma = get(ctl, "denoiser_form", "a", -1) if ctl and "denoiser_form" in ctl else NAN
                if math.isnan(sigma) and arm == "A2":
                    sigma = CONV[m]
                rows.append(dict(model=m, nfe=n, seed=s, variant=arm, sigma_N=sigma, t_N=1 / (1 + sigma) if not math.isnan(sigma) else NAN,
                                 dJ_dt_N=get(sd, "S2", "dJ_dt_N"), dJ_dsigma_N=get(sd, "S2", "dJ_dsigma_N"), heldout_mmd=get(mmd, "J"),
                                 fid10k=get(v10, "fid"), fd_dinov2_10k=get(v10, "fd_dinov2"), fid50k=get(f50, "fid"), fd_dinov2_50k=get(f50, "fd_dinov2")))
(E / "rows.json").write_text(json.dumps(rows, indent=1))
with open(E / "rows.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# Exp B
expb, opt = {}, {}
for m in MODELS:
    r = load(E / "expB" / f"{m}_val10k" / "results.json")
    if r:
        expb[m] = sorted((v["sigma"], v["fid"], get(v, "fd_dinov2")) for v in r["rows"].values() if v["kind"] == "x at sigma")
        o = load(E / "expB" / f"{m}_opt.json")
        opt[m] = o["optimal"] if o else min(expb[m], key=lambda t: t[1])[0]
    load(E / "expB" / f"{m}_50k" / "results.json")  # only to flag it missing; the 50k rows go to expB_summary.json
expb_summary = {}
for m in MODELS:
    for tag in ("val10k", "50k"):
        r = load(E / "expB" / f"{m}_{tag}" / "results.json")
        if r:
            expb_summary.setdefault(m, {})[tag] = {k: dict(sigma=v["sigma"], fid=v["fid"], fd_dinov2=get(v, "fd_dinov2"), nfe_x=v["nfe_x"]) for k, v in r["rows"].items()}
(E / "expB_summary.json").write_text(json.dumps(expb_summary, indent=1))

COL = {"sit": "tab:blue", "edm2": "tab:red"}
SIGFLOOR = 1e-6  # sit's conventional sigma = 1e-5 stays on a log axis


def agg(m, arm, key):
    out = []
    for n in NFES:
        v = np.array([r[key] for r in rows if r["model"] == m and r["nfe"] == n and r["variant"] == arm and not math.isnan(r[key])])
        out.append((n, v.mean(), v.std(), len(v)) if len(v) else (n, NAN, NAN, 0))
    return out


# plot 1
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for m in MODELS:
    a = np.array(agg(m, "A1", "sigma_N"))
    ok = ~np.isnan(a[:, 1])
    if ok.any():
        ax.errorbar(a[ok, 0], a[ok, 1], a[ok, 2], marker="o", capsize=3, color=COL[m], label=f"{m} learned (A1)")
    ax.axhline(CONV[m], color=COL[m], ls="--", lw=1, label=f"{m} conventional {CONV[m]:g}")
    if m in opt:
        ax.axhline(max(opt[m], SIGFLOOR), color=COL[m], ls=":", lw=1.5, label=f"{m} Exp B FID-10k optimum {opt[m]:g}")
ax.set(xscale="log", yscale="log" if any(not np.isnan(r["sigma_N"]) for r in rows) else "linear", xlabel="NFE N", ylabel="learned terminal sigma_N", title="Learned endpoint vs NFE (mean +- std, 3 seeds)")
ax.set_xticks(NFES)
ax.set_xticklabels(NFES)
ax.set_ylim(3e-6, 1)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(E / "plot1_sigmaN_vs_nfe.png", dpi=150)

# plot 2
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, m in zip(axs, MODELS):
    if m in expb:
        s = np.array([(max(a, SIGFLOOR), b) for a, b, _ in expb[m]])
        ax.plot(s[:, 0], s[:, 1], "o-", color=COL[m])
        ax.axvline(CONV[m], color="gray", ls="--", lw=1)
        ax.axvline(max(opt[m], SIGFLOOR), color="k", ls=":", lw=1)
    else:
        ax.text(0.5, 0.5, "missing", transform=ax.transAxes, ha="center")
    ax.set_xlim(5e-7, 0.2)
    ax.set(xscale="log", xlabel="stopping sigma_N (sigma=0 drawn at 1e-6)", ylabel="FID-10k (raw x, reference solver)", title=m)
fig.tight_layout()
fig.savefig(E / "plot2_expB_fid_vs_sigma.png", dpi=150)

# plot 3: dJ/dt_N of A2 (conventional endpoint) vs NFE; |value| on log axis, marker = sign
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for m in MODELS:
    for n in NFES:
        for r in (r for r in rows if r["model"] == m and r["nfe"] == n and r["variant"] == "A2" and not math.isnan(r["dJ_dt_N"])):
            ax.scatter(n, abs(r["dJ_dt_N"]), color=COL[m], marker="^" if r["dJ_dt_N"] > 0 else "v", alpha=0.6, s=30)
    a = np.array(agg(m, "A2", "dJ_dt_N"))
    ok = ~np.isnan(a[:, 1])
    if ok.any():
        ax.plot(a[ok, 0], np.abs(a[ok, 1]), "-", color=COL[m], label=f"{m} |mean dJ/dt_N|")
has3 = any(not math.isnan(r["dJ_dt_N"]) for r in rows if r["variant"] == "A2")
ax.scatter([], [], marker="^", color="gray", label="dJ/dt_N > 0")
ax.scatter([], [], marker="v", color="gray", label="dJ/dt_N < 0")
if not has3:
    ax.text(0.5, 0.5, "missing", transform=ax.transAxes, ha="center")
ax.set_xlim(2.5, 18)
ax.set(xscale="log", yscale="log" if has3 else "linear", xlabel="NFE N", ylabel="|dJ/dt_N| at the conventional endpoint (A2)", title="Endpoint sensitivity (S2 direction)")
ax.set_xticks(NFES)
ax.set_xticklabels(NFES)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(E / "plot3_dJdt_vs_nfe.png", dpi=150)

# table FID(A1) - FID(A2), plus the sign-prediction summary
def mean(m, n, arm, key):
    v = [r[key] for r in rows if r["model"] == m and r["nfe"] == n and r["variant"] == arm and not math.isnan(r[key])]
    return (float(np.mean(v)), len(v)) if v else (NAN, 0)


def fmt(x, nd=3):
    return "missing" if math.isnan(x) else f"{x:.{nd}f}"


lines = ["| model | NFE | FID-10k A1 | FID-10k A2 | A1 - A2 (10k) | n(A1/A2) | FID-50k A1 | FID-50k A2 | A1 - A2 (50k) |", "|---|---|---|---|---|---|---|---|---|"]
for m in MODELS:
    for n in NFES:
        (a1, c1), (a2, c2) = mean(m, n, "A1", "fid10k"), mean(m, n, "A2", "fid10k")
        (b1, _), (b2, _) = mean(m, n, "A1", "fid50k"), mean(m, n, "A2", "fid50k")
        lines.append(f"| {m} | {n} | {fmt(a1)} | {fmt(a2)} | {fmt(a1 - a2)} | {c1}/{c2} | {fmt(b1) if n in (4, 6, 10) else '-'} | {fmt(b2) if n in (4, 6, 10) else '-'} | {fmt(b1 - b2) if n in (4, 6, 10) else '-'} |")
(E / "table_fid_diff.md").write_text("Mean over available seeds. Negative A1 - A2 = the free endpoint is better.\n\n" + "\n".join(lines) + "\n")

sg = ["Does sign(dJ/dt_N) at the conventional endpoint (A2) predict the direction A1's learned endpoint moves? "
      "dJ/dsigma_N < 0 predicts sigma_N(A1) > conventional (J falls as sigma grows). Per (model, NFE, seed).", "",
      "| model | NFE | seed | dJ/dt_N (A2) | dJ/dsigma_N (A2) | sigma_N (A1) | predicted | observed | match |", "|---|---|---|---|---|---|---|---|---|"]
hit = tot = 0
for m in MODELS:
    for n in NFES:
        for s in SEEDS:
            a2 = next(r for r in rows if (r["model"], r["nfe"], r["seed"], r["variant"]) == (m, n, s, "A2"))
            a1 = next(r for r in rows if (r["model"], r["nfe"], r["seed"], r["variant"]) == (m, n, s, "A1"))
            if math.isnan(a2["dJ_dsigma_N"]) or math.isnan(a1["sigma_N"]):
                sg.append(f"| {m} | {n} | {s} | {fmt(a2['dJ_dt_N'], 3)} | missing | {fmt(a1['sigma_N'], 4)} | - | - | - |")
                continue
            pred = "up" if a2["dJ_dsigma_N"] < 0 else "down"
            obs = "up" if a1["sigma_N"] > CONV[m] else "down"
            tot += 1
            hit += pred == obs
            sg.append(f"| {m} | {n} | {s} | {a2['dJ_dt_N']:.3e} | {a2['dJ_dsigma_N']:.3e} | {a1['sigma_N']:.4g} | {pred} | {obs} | {'yes' if pred == obs else 'no'} |")
sg.append(f"\nSign matches: {hit}/{tot} available cells.")
(E / "summary_signs.md").write_text("\n".join(sg) + "\n")
print(f"rows: {len(rows)}; missing outputs: {len(missing)}")
(E / "missing.txt").write_text("\n".join(missing) + "\n")
