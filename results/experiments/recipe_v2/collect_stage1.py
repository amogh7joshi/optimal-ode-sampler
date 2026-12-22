"""Directive F Stage 1 readout (CPU): every arm under recipe_v2 per model and NFE, all metrics per seed and mean +- sd, gain over S2 and z; rules.md.
Incomplete arms are listed, never averaged. Writes tracker/final_bench.csv (S2, the three models), tracker/budget_v2.csv (all arms, SiT and EDM2),
stage1.json, stage1_fid.png. Fields hold no commas (tracker parser)."""
import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from provenance import stamp  # noqa: E402

E = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/recipe_v2")
ARMS = dict(s2_freeendpoint="S2", s4="S4", s2_afs="S2 + AFS", relaxedguidance="S2 + relaxed guidance", frequency4="S2 with 4 frequency bands")
NFES = dict(sit=(3, 4, 5, 6, 8), edm2=(3, 4, 5, 6), flowdcn=(3, 4, 5, 6, 8))
SEEDS = (123, 124, 125)
METRICS = dict(fid50k="fid", clip_top1="clip_top1", clip_top5="clip_top5", precision="precision", recall="recall", inception_score="inception_score", fd_dinov2="fd_dinov2")
LOWER = ("fid50k", "fd_dinov2", "heldout_mmd")
KEYS = (*METRICS, "heldout_mmd", "train_gpu_s")
RECIPE = dict(schedule="cosine", beta2=0.99, bank_size=5000, ema=0.99, lr_scale=1.0, clip=False, batch=64)


def parameters(c: dict, nfe: int, arm: str) -> int:
    """Learned numbers: levels + weights (AFS: one more stage; S4: N - 1 levels, N scales, N (N + 1) / 2 weights)."""
    s2 = lambda n: n + n * (n - 1) // 2  # noqa: E731
    return {"s2_freeendpoint": s2(nfe), "s2_afs": s2(nfe + 1), "s4": 2 * nfe - 1 + nfe * (nfe + 1) // 2,
            "relaxedguidance": s2(nfe) + nfe * (nfe + 1) // 2}.get(arm, c.get("parameter_count"))


def run(model: str, nfe: int, arm: str, seed: int) -> dict | None:
    name = f"{model}_{nfe}steps_mmd_{arm}_seed{seed}"
    files = [E / f"controls/{name}.json", E / f"scores/{name}_50k.json", E / f"heldout/{name}.json"]
    if not all(f.exists() for f in files):
        return None
    c, s, h = (json.loads(f.read_text()) for f in files)
    assert c["steps"] == 750 and c["seed"] == seed and all(c["recipe"][k] == v for k, v in RECIPE.items()), name
    assert s["n"] == 50000 and Path(s["control"]).stem.replace("_combined", "") == name, name
    if model == "edm2":
        assert s["precision_recall_references"] == 10000, name
    return dict(model=model, nfe=nfe, arm=ARMS[arm], seed=seed, **{k: s[v] for k, v in METRICS.items()}, heldout_mmd=h["heldout_mmd"],
                train_gpu_s=c["timing"]["train_gpu_seconds"], gpu=c["timing"]["gpu"], learned_parameters=parameters(c, nfe, arm))


def cells() -> tuple[list[dict], dict, list[str]]:
    rows, cell, missing = [], {}, []
    for model, nfes in NFES.items():
        for nfe in nfes:
            for arm in ARMS:
                if arm != "s2_freeendpoint" and (model == "flowdcn" or nfe == 8):
                    continue
                got = [run(model, nfe, arm, s) for s in SEEDS]
                missing += [f"{model} N{nfe} {arm} s{s}" for s, g in zip(SEEDS, got) if g is None]
                if None in got:
                    continue
                med = st.median(g["fid50k"] for g in got)
                for g in got:
                    g["blow_up"] = "yes" if g["fid50k"] > 1.5 * med else ""
                m = dict(model=model, nfe=nfe, arm=ARMS[arm], seed="mean", learned_parameters=got[0]["learned_parameters"],
                         blow_up=sum(g["blow_up"] == "yes" for g in got) or "")
                for k in KEYS:
                    m[k], m[k + "_sd"] = st.mean(g[k] for g in got), st.stdev(g[k] for g in got)
                base = cell.get((model, nfe, "s2_freeendpoint"))
                if base and arm != "s2_freeendpoint":
                    for k in KEYS[:-1]:
                        m[f"gain_{k}"] = (base[k] - m[k]) * (1 if k in LOWER else -1)
                        m[f"z_{k}"] = m[f"gain_{k}"] / ((base[k + "_sd"] ** 2 + m[k + "_sd"] ** 2) / 3) ** 0.5
                cell[model, nfe, arm] = m
                rows += got + [m]
    return rows, cell, missing


def write(name: str, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    (E / "tracker").mkdir(exist_ok=True)
    with open(E / f"tracker/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def figure(cell: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip(ARMS, ("#191919", "#257de0", "#f47230", "#00b894", "#6a4ce2")))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, model in zip(axes, NFES):
        for i, arm in enumerate(ARMS):
            c = [(n, cell[model, n, arm]) for n in NFES[model] if (model, n, arm) in cell]
            if c:
                ax.errorbar([n + 0.06 * (i - 2) for n, _ in c], [m["fid50k"] for _, m in c], yerr=[m["fid50k_sd"] for _, m in c], marker="o", ms=5, lw=2,
                            color=colors[arm], label=ARMS[arm])
        ax.set_yscale("log")
        ticks = [t for t in (2, 3, 4, 5, 6, 8, 10, 15, 20, 30) if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]]
        ax.set_yticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xticks(NFES[model])
        ax.set_title(dict(sit="SiT-XL/2 (CFG 1.375)", edm2="EDM2-S (autoguidance 1.4)", flowdcn="FlowDCN-XL (CFG 1.375)")[model], loc="left", fontsize=10)
        ax.set_xlabel("NFE")
        ax.grid(axis="y", color="#eeeeee")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("FID-50k (3 seeds, bars: sd)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(E / "stage1_fid.png", dpi=160)


if __name__ == "__main__":
    rows, cell, missing = cells()
    write("final_bench", [r for r in rows if r["arm"] == "S2"])
    write("budget_v2", [r for r in rows if r["model"] != "flowdcn" and r["nfe"] != 8])
    (E / "stage1.json").write_text(json.dumps(stamp(dict(rows=rows, missing=missing)), indent=1))
    figure(cell)
    for m in cell.values():
        print(f"{m['model']:7s} N{m['nfe']} {m['arm']:26s} FID {m['fid50k']:6.2f}±{m['fid50k_sd']:.2f} top1 {100 * m['clip_top1']:.1f} top5 {100 * m['clip_top5']:.1f} P {m['precision']:.3f} R {m['recall']:.3f} "
              f"IS {m['inception_score']:.0f} FD {m['fd_dinov2']:.0f} MMD {m['heldout_mmd']:.2e} {m['train_gpu_s'] / 60:.0f}min" + (f" | gain {m['gain_fid50k']:+.2f} z {m['z_fid50k']:+.1f}" if "z_fid50k" in m else "") + (f" blow-ups {m['blow_up']}" if m["blow_up"] else ""))
    print("missing", len(missing), missing[:8])
