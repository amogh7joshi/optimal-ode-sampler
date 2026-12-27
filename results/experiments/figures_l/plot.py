"""Directive L, all figures (CPU). Reads only results CSVs / JSONs and the images of sample.py; writes PNG (200 dpi) and PDF to
<main checkout>/results/figures/L, plus the missing cells of each figure in <figure>_missing.txt.

python results/experiments/figures_l/plot.py [L1 L2 L3 L4 L5 L6]

Cells: recipe_v2 (budget_v2.csv, query_learned.csv, Stage 2 score JSONs with all 3 seeds). A cell without a complete recipe_v2 set falls back to an earlier-recipe
run at the same setting and is drawn hollow / labelled "(earlier recipe)". Mean and sample SD over seeds 123-125; baselines are single runs.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

MAIN = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
X, OUT = MAIN / "results/experiments", MAIN / "results/figures/L"
CLASS_NAMES = "/scratch/gpfs/FHEIDE/data_original/imagenet/class_names.txt"
CLASSES = [int(c) for c in np.random.default_rng(0).choice(1000, 8, replace=False)]
STRIP_CLASSES, STRIP_NOISES, NFES, SEEDS = 4, 12, (3, 4, 6), (123, 124, 125)
MODELS = dict(sit="SiT", edm2="EDM2")

PURPLE, TEAL, CORAL, GRAY, BLACK, SLATE = "#6A4BB5", "#12897B", "#E5674B", "#8A8A8A", "#000000", "#48689A"
S2 = dict(color=SLATE, ls="-", marker="o", lw=2, label="S2 (MMD, free endpoint)")
JOINT = dict(color=BLACK, ls="-", marker="s", lw=2, label="S2 + AFS (joint)")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.grid": True, "grid.color": "#E6E6E6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "xtick.color": "#444444", "ytick.color": "#444444"})


def table(path: str) -> list[dict]:
    return list(csv.DictReader(open(X / path)))


BENCH, METRICS = table("recipe_v2/tracker/main_benchmark_v2.csv"), table("recipe_v2/tracker/main_metrics.csv")
RUNS = table("recipe_v2/tracker/budget_v2.csv") + table("query_placement/tracker/query_learned.csv")


def summary(rows: list[dict], source: str) -> dict:
    out = dict(source=source)
    for k in ("fid", "precision", "recall"):
        v = [r[k] for r in rows if r.get(k) is not None]
        if len(v) == len(SEEDS):
            out[k], out[k + "_sd"] = float(np.mean(v)), float(np.std(v, ddof=1))
    return out


def arm(model: str, nfe: int, name: str) -> dict | None:
    """Stage 1 / Directive I arm, mean over seeds."""
    for r in RUNS:
        if (r["model"], r["nfe"], r["arm"], r["seed"]) == (model, str(nfe), name, "mean"):
            return dict(source="recipe_v2", **{a + s: float(r[b + s]) for a, b in (("fid", "fid50k"), ("precision", "precision"), ("recall", "recall")) for s in ("", "_sd")})
    return None


def fixed(model: str, nfe: int, cost: str) -> dict | None:
    """S2 at the fixed endpoint: Stage 2, else the earlier recipe (SiT: cfg_ablation at CFG 1.375; EDM2 MMD: endpoint study, FID only)."""
    paths = [X / f"recipe_v2/scores/{model}_{nfe}steps_{'latentmse' if cost == 'mse' else 'mmd'}_s2_fixedendpoint_seed{s}_50k.json" for s in SEEDS]
    earlier = [X / f"cfg_ablation/scores/g1.375_N{nfe}_{cost}_fixed_s{s}_at1.375.json" if model == "sit" else X / f"endpoint/scores/edm2_N{nfe}_s{s}_A2_50k.json" for s in SEEDS]
    if model == "edm2" and cost == "mse":
        earlier = []
    for files, source in ((paths, "recipe_v2"), (earlier, "earlier")):
        if files and all(p.exists() for p in files):
            return summary([json.loads(p.read_text()) for p in files], source)
    return None


def bench(model: str, key: str, nfe: int) -> float | None:
    return next((float(r["value"]) for r in BENCH if (r["model_key"], r["method_key"], r["nfe"], r["metric"], r["status"]) == (model, key, str(nfe), "fid50k", "done")), None)


def best_training_free(model: str, nfe: int) -> dict:
    """The training-free solver with the lowest FID-50k at this NFE."""
    return min((r for r in BENCH if (r["model_key"], r["nfe"], r["metric"], r["status"], r["method_group"]) == (model, str(nfe), "fid50k", "done", "training_free")),
               key=lambda r: float(r["value"]))


def metrics(model: str, nfe) -> list[dict]:
    """Rows of main_metrics (other methods) with numbers or None."""
    num = lambda v: float(v) if v else None  # noqa: E731
    return [dict(r, fid=num(r["fid50k"]), precision=num(r["precision"]), recall=num(r["recall"])) for r in METRICS if (r["model"], r["nfe"]) == (model, str(nfe))]


def save(fig, name: str, missing: list[str] | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
    plt.close(fig)
    if missing is not None:
        (OUT / f"{name}_missing.txt").write_text("\n".join(missing or ["none"]) + "\n")
    print(name, "| missing:", "; ".join(missing or []) or "none", flush=True)


# L1 ------------------------------------------------------------------------------------------------------------------------------------------------------
SPAN = (3, 4, 5, 6)
AXES = dict(
    target=[("Paired-MSE target, fixed endpoint", lambda m, n: fixed(m, n, "mse"), SPAN, dict(color=PURPLE, marker="v", ls="--")),
            ("MMD, fixed endpoint", lambda m, n: fixed(m, n, "mmd"), SPAN, dict(color=PURPLE, marker="D", ls="-"))],
    boundary=[("MMD, fixed endpoint", lambda m, n: fixed(m, n, "mmd"), SPAN, dict(color=TEAL, marker="D", ls="-")),
              ("Query placement only", lambda m, n: arm(m, n, "query placement"), (4, 6), dict(color=TEAL, marker="^", ls="")),
              ("Free first-step sum only", lambda m, n: arm(m, n, "free row sums"), (4, 6), dict(color=TEAL, marker="P", ls=""))],
    interior=[("S4", lambda m, n: arm(m, n, "S4"), SPAN, dict(color=CORAL, marker="D", ls="-")),
              ("S2 + relaxed guidance", lambda m, n: arm(m, n, "S2 + relaxed guidance"), SPAN, dict(color=CORAL, marker="^", ls="--")),
              ("S2 with 4 frequency bands", lambda m, n: arm(m, n, "S2 with 4 frequency bands"), SPAN, dict(color=CORAL, marker="v", ls=":"))])


def segments(ns: list[int]) -> list[list[int]]:
    """Runs of consecutive NFE: a line never bridges a missing cell."""
    out = []
    for n in ns:
        if out and n == out[-1][-1] + 1:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def draw(ax, cells: dict, key: str, shift: float, style: dict) -> None:
    style = dict(style)
    label, have = style.pop("label"), {n: c for n, c in cells.items() if c and key in c}
    for run in segments(sorted(have)):
        ax.plot([n + shift for n in run], [have[n][key] for n in run], color=style["color"], ls=style["ls"] or "none", lw=style.get("lw", 1.6), zorder=3)
    for n, c in have.items():
        old = c["source"] == "earlier"
        ax.errorbar(n + shift, c[key], yerr=c.get(key + "_sd"), color=style["color"], marker=style["marker"], ms=style.get("ms", 7), mfc="white" if old else style["color"],
                    mec=style["color"] if old else "white", mew=1.3 if old else 0.7, elinewidth=1.2, capsize=2, ls="none", zorder=4)
    for old in sorted({c["source"] == "earlier" for c in have.values()}):
        joined = any(len(run) > 1 for run in segments(sorted(have))) or not style["marker"]
        ax.plot([], [], color=style["color"], ls=(style["ls"] or "none") if joined else "none", lw=style.get("lw", 1.6), marker=style["marker"], ms=6, mfc="white" if old else style["color"],
                mec=style["color"], label=label + (" (earlier recipe)" if old else ""))


def figure_l1(model: str, axis: str) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.3))
    fig.subplots_adjust(wspace=0.25)
    series = [("S2", {n: arm(model, n, "S2") for n in SPAN}, S2)]
    for label, get, ns, style in AXES[axis]:
        series.append((label, {n: get(model, n) for n in ns}, dict(style, label=label)))
    series.append(("S2 + AFS", {n: arm(model, n, "S2 + AFS") for n in SPAN}, JOINT))
    missing = []
    best = {n: best_training_free(model, n) for n in SPAN}
    rows = {n: {r["method"].split(" (")[0].split(";")[0]: r for r in metrics(model, n)} for n in SPAN}
    names = {n: b["method_label"].split(" (")[0] for n, b in best.items()}
    recall = {n: rows[n].get(names[n], {}).get("recall") for n in SPAN}
    key, short = ("dss_retrained", "DSS") if model == "sit" else ("gas_full", "GAS")
    learned = {n: rows[n].get(short, {}).get("recall") for n in SPAN}
    free = {n: dict(source="run", fid=float(b["value"])) for n, b in best.items()}
    style = dict(color=GRAY, ls="--", marker="", lw=1.6)
    spell = lambda names: "; ".join(f"{v} at {', '.join(str(n) for n in SPAN if names[n] == v)}" for v in dict.fromkeys(names.values())) if len(set(names.values())) > 1 else names[3]  # noqa: E731
    draw(axs[0], free, "fid", 0, dict(style, label=f"Best training-free solver ({spell(names)})"))
    if any(v is None for v in recall.values()):  # its recall was never measured: the best solver that has one
        missing.append(f"recall of {spell(names)} (best training-free by FID); recall panel shows the best training-free solver with a measured recall")
        names = {n: min((r for r in metrics(model, n) if r["kind"] == "training_free" and r["recall"] is not None), key=lambda r: r["fid"]) for n in SPAN}
        recall, names = {n: r["recall"] for n, r in names.items()}, {n: r["method"] for n, r in names.items()}
        draw(axs[1], {n: dict(source="run", recall=v) for n, v in recall.items()}, "recall", 0, dict(style, ls=(0, (1.2, 1.4)), label=f"{spell(names)} (recall panel only)"))
    else:
        draw(axs[1], {n: dict(source="run", recall=v) for n, v in recall.items()}, "recall", 0, dict(style, label="_"))
    gas = {n: dict(source="run", fid=bench(model, key, n)) for n in SPAN if bench(model, key, n) is not None}
    draw(axs[0], gas, "fid", 0, dict(color=GRAY, ls="", marker="X", ms=7, label=f"{short} (learned baseline)"))
    draw(axs[1], {n: dict(source="run", recall=v) for n, v in learned.items() if v is not None}, "recall", 0, dict(color=GRAY, ls="", marker="X", ms=7, label="_"))
    missing += [f"{short} recall at {n} steps" for n in gas if learned[n] is None]
    offsets = np.linspace(-0.16, 0.16, len(series))
    for (label, cells, style), dx in zip(series, offsets):
        for ax, k in zip(axs, ("fid", "recall")):
            draw(ax, cells, k, dx, style)
        for n, c in cells.items():
            missing += [f"{label}: {k} at {n} steps" for k in ("FID", "recall") if not c or k.lower() not in c]
    axs[0].set_yscale("log")
    ticks = [2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 80]
    axs[0].yaxis.set_major_locator(FixedLocator(ticks))
    axs[0].yaxis.set_major_formatter(ScalarFormatter())
    axs[0].yaxis.set_minor_locator(NullLocator())
    for ax, name, letter in zip(axs, ("FID-50k", "Recall"), "ab"):
        ax.set(xlabel="Network calls (NFE)", ylabel=name, xticks=SPAN, xlim=(2.7, 6.3))
        ax.text(-0.14, 1.03, f"({letter})", transform=ax.transAxes, fontweight="bold")
    seen = {}
    for ax in axs:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(seen.values(), seen.keys(), loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, columnspacing=2.5, handlelength=2.8)
    save(fig, f"L1_{axis}_{model}", missing)


# L2 ------------------------------------------------------------------------------------------------------------------------------------------------------
LABEL_AT = dict(  # offset points (dx, dy) and alignment of each label in the zoomed panel
    sit={"S2": (4, -15, "center"), "Free first-step sum": (12, -16, "right"), "S2 + AFS": (0, 9, "center"), "S4": (-10, -2, "right"), "Relaxed guidance": (10, 3, "left"),
         "Reference solver": (0, 10, "center"), "Real images": (0, 11, "center"), "Query placement": (0, -15, "center"), "Adams-Bashforth 3": (-9, -3, "right")},
    edm2={"S2": (6, 9, "left"), "Free first-step sum": (-7, -14, "right"), "S2 + AFS": (4, 10, "center"), "S4": (4, -15, "center"), "Relaxed guidance": (10, 3, "left"),
          "Reference solver": (0, 10, "center"), "Query placement": (0, 9, "center"), "MMD target,\nfixed endpoint": (6, -38, "left"), "Paired-MSE target,\nfixed endpoint": (10, -8, "left")})
ZOOM = dict(sit=((0.375, 0.69), (0.63, 0.87)), edm2=((0.415, 0.615), (0.54, 0.86)))


def figure_l2(model: str) -> None:
    missing, points, arrows = [], {}, []

    def point(label: str, c: dict | None, color: str, marker: str = "o", ms: float = 8) -> bool:
        if not c or c.get("recall") is None or c.get("precision") is None:
            missing.append(f"{label}: no precision / recall")
            return False
        points[label] = (c["recall"], c["precision"], color, marker, ms)
        return True

    for r in metrics(model, 4):
        label = r["method"].split(" (")[0].split(";")[0]
        if r["kind"] == "training_free":
            point(label, r, GRAY)
        elif label == ("DSS" if model == "sit" else "GAS"):
            point(label, r, GRAY, "X", 9)
    for r in metrics(model, ""):
        real = r["method"].startswith("Real")
        point("Real images" if real else "Reference solver", r, GRAY, "*" if real else "s", 14 if real else 8)
    mse, mmd = fixed(model, 4, "mse"), fixed(model, 4, "mmd")
    if mse and mmd and mse["source"] == mmd["source"] == "recipe_v2":
        a, b = "Paired-MSE target,\nfixed endpoint", "MMD target,\nfixed endpoint"
        point(a, mse, PURPLE, "v")
        point(b, mmd, PURPLE, "D")
        arrows.append((a, b, PURPLE))
    else:
        missing.append("paired -> distribution target arrow: no complete Stage 2 cells")
    point("S2", arm(model, 4, "S2"), SLATE)
    for label, name, color, marker in (("Query placement", "query placement", TEAL, "^"), ("Free first-step sum", "free row sums", TEAL, "P"), ("S2 + AFS", "S2 + AFS", BLACK, "s"),
                                       ("S4", "S4", CORAL, "D"), ("Relaxed guidance", "S2 + relaxed guidance", CORAL, "^")):
        if point(label, arm(model, 4, name), color, marker):
            arrows.append(("S2", label, color))

    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.7), gridspec_kw=dict(width_ratios=[1, 1.75], wspace=0.2))
    (x0, x1), (y0, y1) = ZOOM[model]
    outside = sorted((n for n, p in points.items() if not (x0 < p[0] < x1 and y0 < p[1] < y1)), key=lambda n: points[n][1])
    for ax in axs:
        for x, y, color, marker, ms in points.values():
            ax.plot(x, y, color=color, marker=marker, ms=ms if ax is axs[1] else 0.7 * ms, mec="white", mew=0.7, ls="none", zorder=5)
        for a, b, color in arrows:
            ax.annotate("", points[b][:2], points[a][:2], zorder=4, arrowprops=dict(arrowstyle="-|>,head_width=0.2,head_length=0.4", color=color, lw=1.7 if ax is axs[1] else 1,
                                                                                  shrinkA=5, shrinkB=5, mutation_scale=10 if ax is axs[1] else 6))
        ax.set(xlabel="Recall", ylabel="Precision")
    axs[0].margins(0.12)
    axs[0].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#999999", lw=0.9, ls=":"))
    for k, n in enumerate(outside):  # overview: only the points outside the zoom are named
        close = k and abs(points[n][1] - points[outside[k - 1]][1]) < 0.02
        axs[0].annotate(n, points[n][:2], (7, 5 if close else -6), textcoords="offset points", fontsize=8, color="#222222")
    axs[1].set(xlim=(x0, x1), ylim=(y0, y1))
    for n in points.keys() - set(outside):
        dx, dy, ha = LABEL_AT[model].get(n, (9, -3, "left"))
        axs[1].annotate(n, points[n][:2], (dx, dy), textcoords="offset points", ha=ha, fontsize=8.5, color="#222222", zorder=6)
    for ax, letter, note in zip(axs, "ab", ("all points", "dotted box of (a)")):
        ax.text(0, 1.03, f"({letter}) ", transform=ax.transAxes, fontweight="bold")
        ax.text(0.09 if letter == "a" else 0.055, 1.03, note, transform=ax.transAxes, color="#444444")
    handles = [plt.Line2D([], [], color=c, lw=2, label=l) for c, l in ((PURPLE, "Target"), (TEAL, "Boundary"), (CORAL, "Interior"), (BLACK, "Joint sampler"), (GRAY, "Baselines, reference, real images"))
               if c != PURPLE or any(p[2] == PURPLE for p in points.values())]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=5, fontsize=8.5)
    save(fig, f"L2_precision_recall_{model}", missing)


# L3 ------------------------------------------------------------------------------------------------------------------------------------------------------
def figure_l3() -> None:
    row = {r["method"].split(" (")[0].split(";")[0]: r for r in metrics("sit", 4)}
    bars = [("Adams-Bashforth 3", row["Adams-Bashforth 3"], GRAY), ("Paired target,\nfixed endpoint", fixed("sit", 4, "mse"), PURPLE), ("MMD,\nfixed endpoint", fixed("sit", 4, "mmd"), PURPLE),
            ("+ free endpoint\n(= S2)", arm("sit", 4, "S2"), TEAL), ("+ query\nplacement", arm("sit", 4, "query placement"), TEAL),
            ("+ free first-step\nsum (= S2 + AFS)", arm("sit", 4, "S2 + AFS"), BLACK)]
    fig, (ax, low) = plt.subplots(2, 1, figsize=(7.6, 4.8), sharex=True, gridspec_kw=dict(height_ratios=[3.2, 1], hspace=0.08))
    missing, labels = [], []
    top = max(c["fid"] for _, c, _ in bars if c)
    for i, (label, c, color) in enumerate(bars):
        flat = label.replace("\n", " ")
        if c is None:
            ax.bar(i, top / 3, 0.62, color="white", edgecolor=color, hatch="///", lw=1)
            ax.text(i, top / 3 + 0.3, "pending", ha="center", color="#444444")
            missing.append(f"{flat}: pending")
        else:
            old = c.get("source") == "earlier"
            ax.bar(i, c["fid"], 0.62, color=color, alpha=0.55 if old else 1, yerr=c.get("fid_sd"), error_kw=dict(ecolor="#444444" if color != BLACK else GRAY, capsize=3, lw=1.2))
            ax.text(i, c["fid"] + c.get("fid_sd", 0) + 0.25, f"{c['fid']:.2f}", ha="center", color="#222222")
            low.errorbar(i, c["recall"], yerr=c.get("recall_sd"), color=color, marker="o", ms=7, mfc="white" if old else color, capsize=3, ls="none")
            if old:
                label += "\n(earlier recipe)"
                missing.append(f"{flat}: no recipe_v2 score yet, earlier recipe shown")
        labels.append(label)
    dss = row["DSS"]
    for a, v in ((ax, dss["fid"]), (low, dss["recall"])):
        a.axhline(v, color=GRAY, ls="--", lw=1.4, zorder=1)
        a.grid(axis="x", visible=False)
    ax.text(5.42, dss["fid"] + 0.35, f"DSS {dss['fid']:.2f}", ha="right", color="#555555")
    ax.set(ylabel="FID-50k", ylim=(0, top * 1.1), yticks=range(0, 21, 5))
    low.set(ylabel="Recall", xticks=range(len(bars)), xticklabels=labels)
    low.margins(y=0.15)
    low.tick_params(axis="x", labelsize=8, length=0)
    ax.tick_params(axis="x", length=0)
    fig.align_ylabels()
    save(fig, "L3_staircase_sit", missing)


# L4 - L6 -------------------------------------------------------------------------------------------------------------------------------------------------
def names() -> list[str]:
    lines = Path(CLASS_NAMES).read_text().splitlines()
    return [(n := lines[c].split(",")[0].strip())[0].upper() + n[1:] for c in CLASSES]


def tiles(fig, spec, images: list, titles=None, side=None, under=None, size: int = 256) -> None:
    """One row of images; None = an empty cell."""
    from PIL import Image

    for k, image in enumerate(images):
        ax = fig.add_subplot(spec[k])
        ax.set(xticks=[], yticks=[])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.imshow(np.asarray(Image.fromarray(image).resize((size, size), Image.LANCZOS)) if image.shape[0] != size else image, interpolation="none")
        if titles:
            ax.set_title(titles[k], fontsize=8, pad=3)
        if side and k == 0:
            ax.set_ylabel(side, rotation=0, ha="right", va="center", fontsize=8.5, labelpad=6)
        if under:
            ax.set_xlabel(under[k], fontsize=8, labelpad=2)


def image_figure(name: str, rows: list[tuple[str, str, slice]], columns: int, titles, tile: float) -> None:
    """rows: (label, file stem, slice of its images)."""
    have, missing = [], []
    for label, stem, part in rows:
        path = OUT / "samples" / f"{stem}.npy"
        if path.exists():
            have.append((label, np.load(path)[part]))
        else:
            missing.append(label.replace("\n", " "))
    fig = plt.figure(figsize=(columns * tile, len(have) * tile))
    grid = fig.add_gridspec(len(have), columns, wspace=0.03, hspace=0.03)
    for r, (label, images) in enumerate(have):
        tiles(fig, [grid[r, k] for k in range(columns)], list(images), [t.replace(" ", "\n") if len(t) > 14 else t for t in titles] if titles and r == 0 else None, label)
    save(fig, name, missing)


OURS_ROWS = [("S2", "4_s2"), ("S4", "4_s4"), ("S2 + relaxed\nguidance", "4_relaxed"), ("S2 + AFS", "4_afs"), ("Reference\nsolver", "reference")]


def figure_l4(model: str, nfe: int) -> None:
    free = best_training_free(model, nfe)["method_label"].split(" (")[0]
    rows = [("Euler", "euler"), (free, "training_free")]
    rows += [("DSS", "dss")] if model == "sit" else [("GAS", "gas")] if nfe == 4 else []
    rows += [("S2", "s2"), ("S4", "s4"), ("S2 + relaxed\nguidance", "relaxed"), ("S2 + AFS", "afs")]
    rows = [(l, f"{model}_grid_{nfe}_{m}", slice(None)) for l, m in rows] + [("Reference\nsolver", f"{model}_grid_reference", slice(None))]
    image_figure(f"L4_samples_{model}_{nfe}steps", rows, len(CLASSES), names(), 1.28)


def figure_l5(model: str) -> None:
    for c in range(STRIP_CLASSES):
        part = slice(c * STRIP_NOISES, (c + 1) * STRIP_NOISES)
        image_figure(f"L5_diversity_{model}_4steps_class{CLASSES[c]}", [(l, f"{model}_strip_{m}", part) for l, m in OURS_ROWS], STRIP_NOISES, None, 1.0)


def figure_l6() -> None:
    levels = json.loads((OUT / "samples/sit.json").read_text())["call_levels"]
    fig = plt.figure(figsize=(11.6, 6.6))
    outer = fig.add_gridspec(1, 2, wspace=0.05)
    for b, (method, label) in enumerate((("s2", "S2"), ("afs", "S2 + AFS"))):
        images = np.load(OUT / "samples" / f"sit_calls_4_{method}.npy")
        grid = outer[b].subgridspec(STRIP_CLASSES, 4, wspace=0.04, hspace=0.16)
        under = [f"σ = {s:,.0f}" if s >= 100 else f"σ = {s:.3g}" for s in levels[method]]
        for c in range(STRIP_CLASSES):
            tiles(fig, [grid[c, k] for k in range(4)], list(images[:, c]), [f"Call {k + 1}" for k in range(4)] if c == 0 else None, names()[c].replace(" ", "\n") if b == 0 else None, under)
        box = outer[b].get_position(fig)
        fig.text((box.x0 + box.x1) / 2, box.y1 + 0.035, label, ha="center", fontsize=10.5, fontweight="bold")
    save(fig, "L6_first_step_sit_4steps", [])


def main(which: list[str]) -> None:
    if "L1" in which:
        for model in MODELS:
            for axis in AXES:
                figure_l1(model, axis)
    if "L2" in which:
        for model in MODELS:
            figure_l2(model)
    if "L3" in which:
        figure_l3()
    if "L4" in which:
        for model in MODELS:
            for nfe in NFES:
                figure_l4(model, nfe)
    if "L5" in which:
        for model in MODELS:
            figure_l5(model)
    if "L6" in which:
        figure_l6()


if __name__ == "__main__":
    main(sys.argv[1:] or ["L1", "L2", "L3", "L4", "L5", "L6"])
