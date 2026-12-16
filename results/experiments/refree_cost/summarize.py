"""CPU-only readout of the reference-free residual statistic (scripts/residual_stat.py outputs in {edm2,sit}/rows.csv).
Run from the repo root: python results/experiments/refree_cost/summarize.py
Writes, next to this file: plot_K_vs_sigma.png (|K| vs sigma on log axes, filled marker K > 0, open marker K <= 0; one panel per
model x kernel, one line per sampler), pass_table.md (Spearman(K, FID) over the samplers, floor ratio K(reference) / K(Euler 4),
CI separation of ours free 4 NFE vs the reference and vs DPM-Solver++ 4 NFE, pass = Spearman >= 0.9 and floor < 0.1) and
summary.md (passing pairs per model, numbers only).
"""
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
MODELS, KERNELS = ("edm2", "sit"), ("latent_gauss", "dino_gauss", "dino_cubic")
DPM = dict(edm2="dpmpp3m", sit="dpmpp2m")
LABELS = dict(euler="Euler 4", dpmpp3m="DPM-Solver++(3M) 4", dpmpp2m="DPM-Solver++(2M) 4", ipndm="iPNDM 4", ab3="AB3 4",
              ours_free_n4="ours free 4", ours_fixed_n4="ours fixed 4", ours_free_n6="ours free 6", reference="reference")
COLORS = dict(euler="#d62728", dpmpp3m="#ff7f0e", dpmpp2m="#ff7f0e", ipndm="#8c564b", ab3="#8c564b", ours_free_n4="#1f77b4",
              ours_fixed_n4="#17becf", ours_free_n6="#2ca02c", reference="#000000")


def load() -> dict:
    rows = {}
    for m in MODELS:
        path = HERE / m / "rows.csv"
        if path.exists():
            with open(path) as fh:
                rows[m] = [dict(r, **{k: float(r[k]) for k in ("endpoint", "sigma", "K", "K_norm", "std", "ci_lo", "ci_hi", "fid")}) for r in csv.DictReader(fh)]
    return rows


def separated(a: dict, b: dict) -> bool:
    return a["ci_hi"] < b["ci_lo"] or b["ci_hi"] < a["ci_lo"]


def table(rows: dict) -> list[dict]:
    out = []
    for m, rs in rows.items():
        for s in sorted({r["sigma"] for r in rs}):
            for k in KERNELS:
                cell = {r["sampler"]: r for r in rs if r["sigma"] == s and r["kernel"] == k}
                have = [r for r in cell.values() if not math.isnan(r["fid"])]
                rho = spearmanr([r["K"] for r in have], [r["fid"] for r in have]).statistic if len(have) > 2 else math.nan
                ref, eul, ours, dpm = (cell.get(n) for n in ("reference", "euler", "ours_free_n4", DPM[m]))
                floor = ref["K"] / eul["K"] if ref and eul else math.nan
                out.append(dict(model=m, sigma=s, kernel=k, n_samplers=len(have), spearman=rho, floor=floor,
                                euler_K_nonpositive=bool(eul and eul["K"] <= 0), ref_K_negative=bool(ref and ref["K"] < 0),
                                sep_ref=separated(ours, ref) if ours and ref else None, sep_dpm=separated(ours, dpm) if ours and dpm else None,
                                fid10k=[n for n, r in cell.items() if "fid10k" in r["fid_kind"]],
                                passed=bool(rho >= 0.9 and floor < 0.1) if not (math.isnan(rho) or math.isnan(floor)) else False))
    return out


def plot(rows: dict) -> None:
    fig, axes = plt.subplots(len(MODELS), len(KERNELS), figsize=(4.2 * len(KERNELS), 3.6 * len(MODELS)), squeeze=False)
    for i, m in enumerate(MODELS):
        for j, k in enumerate(KERNELS):
            ax = axes[i, j]
            ax.set_title(f"{m} / {k}", fontsize=10)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("sigma")
            ax.set_ylabel("|K|")
            for name in LABELS:
                pts = sorted((r["sigma"], r["K"]) for r in rows.get(m, []) if r["sampler"] == name and r["kernel"] == k)
                if not pts:
                    continue
                c = COLORS[name]
                ax.plot([p[0] for p in pts], [abs(p[1]) or 1e-300 for p in pts], "-", color=c, lw=1.2, label=LABELS[name])
                for s, v in pts:
                    ax.plot(s, abs(v) or 1e-300, "o", ms=5, color=c, markerfacecolor=c if v > 0 else "white")
            if not rows.get(m):
                ax.text(0.5, 0.5, "no rows yet", transform=ax.transAxes, ha="center")
    handles = {l: h for ax in axes.flat for h, l in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.text(0.01, 0.01, "filled: K > 0, open: K <= 0 (plotted as |K|)", fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(HERE / "plot_K_vs_sigma.png", dpi=150)


def fmt(v, spec=".3g") -> str:
    return "nan" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, spec)


def main() -> None:
    rows = load()
    plot(rows)
    t = table(rows)
    lines = ["| model | sigma | kernel | Spearman(K, FID) | floor K(ref)/K(Euler4) | ours4 vs ref CI sep | ours4 vs DPM++4 CI sep | pass |",
             "|---|---|---|---|---|---|---|---|"]
    for r in t:
        floor = fmt(r["floor"]) + (" (K(Euler4) <= 0)" if r["euler_K_nonpositive"] else "") + (" (K(ref) < 0)" if r["ref_K_negative"] else "")
        lines.append(f"| {r['model']} | {r['sigma']:g} | {r['kernel']} | {fmt(r['spearman'])} (n={r['n_samplers']}) | {floor} | "
                     f"{r['sep_ref']} | {r['sep_dpm']} | {'PASS' if r['passed'] else 'fail'} |")
    tenk = sorted({f"{r['model']}: {', '.join(r['fid10k'])}" for r in t if r["fid10k"]})
    lines += ["", "FID-10k used where FID-50k is missing: " + ("; ".join(tenk) if tenk else "none"),
              "Spearman is signed (positive = K rises with FID). The floor ratio is taken as is; a negative K(ref) gives a negative ratio, which counts as < 0.1. CI = bootstrap 95% over samples on the draw-averaged pair terms."]
    (HERE / "pass_table.md").write_text("\n".join(lines) + "\n")
    summ = []
    for m in rows:
        p = [r for r in t if r["model"] == m and r["passed"]]
        summ.append(f"{m}: {len(p)} / {sum(r['model'] == m for r in t)} pass")
        summ += [f"  sigma {r['sigma']:g} {r['kernel']}: spearman {fmt(r['spearman'])} floor {fmt(r['floor'])}" for r in p]
    (HERE / "summary.md").write_text("\n".join(summ) + "\n")
    print("\n".join(lines + [""] + summ))


if __name__ == "__main__":
    main()
