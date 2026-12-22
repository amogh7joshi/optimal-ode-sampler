"""Directive H Stage B readout (CPU): default (the reused converged_reruns controls, rescored) vs combined recipe per model, NFE and solver family,
3 seeds: FID-50k, CLIP top-1 / top-5, precision, recall, IS (one 50k sample set per run), seed spread, blow-ups (FID-50k > 1.5 x the arm's
median), FID-10k (validation noise), held-out MMD, training GPU time. gain > 0 = the combined recipe is better; z = gain / SE, SE =
sqrt(sd_default^2/3 + sd_combined^2/3). Writes confirm/hparam_confirm.csv (tracker dataset)."""
import csv
import json
import statistics as st
from pathlib import Path

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments")
E, OLD = M / "hparam_tuning/confirm", M / "converged_reruns"
FAMILIES = dict(s2_freeendpoint="S2", s4="S4", s2_afs="S2 + AFS")
SEEDS = (123, 124, 125)
METRICS = dict(fid50k="fid", clip_top1="clip_top1", clip_top5="clip_top5", precision="precision", recall="recall", inception_score="inception_score")
KEYS = [*METRICS, "fid10k", "heldout_mmd", "train_gpu_s"]
LOWER = ("fid50k", "fid10k", "heldout_mmd", "train_gpu_s")


def read(p):
    return json.loads(p.read_text()) if p.exists() else None


def run(base, recipe, seed):
    name = f"{base}_seed{seed}"
    if recipe == "default":
        files = (E / f"scores/{name}_default_50k.json", OLD / f"controls/{name}.json", OLD / f"scores/{name}_val10k.json", OLD / f"heldout/{name}.json")
    else:
        name = f"{base}_combined_seed{seed}"
        files = (E / f"scores/{name}_50k.json", E / f"controls/{name}.json", E / f"scores/{name}_val10k.json", E / f"heldout/{name}.json")
    s, c, f10, h = map(read, files)
    if not (s and c and f10 and h):
        return None
    assert s["n"] == 50000 and c["steps"] * c["batch"] == 48000, name
    return dict({k: s[v] for k, v in METRICS.items()}, fid10k=f10["fid"], heldout_mmd=h["heldout_mmd"], train_gpu_s=c["timing"]["train_gpu_seconds"])


rows, missing = [], []
for model in ("sit", "edm2"):
    for nfe in (4, 6):
        for arm, family in FAMILIES.items():
            cell = {}
            for recipe in ("default", "combined"):
                got = [run(f"{model}_{nfe}steps_mmd_{arm}", recipe, s) for s in SEEDS]
                if None in got:
                    missing += [f"{model} N{nfe} {arm} {recipe} s{s}" for s, g in zip(SEEDS, got) if g is None]
                    continue
                med = st.median(g["fid50k"] for g in got)
                row = dict(model=model, nfe=nfe, solver=family, recipe=recipe, lr_scale=0.5 if (recipe, arm) == ("combined", "s2_afs") else 1, seeds=3)
                for k in KEYS:
                    v = [g[k] for g in got]
                    row[k], row[k + "_sd"] = st.mean(v), st.stdev(v)
                row.update(fid50k_seeds=" / ".join(f"{g['fid50k']:.2f}" for g in got), fid50k_median=med, blow_ups=sum(g["fid50k"] > 1.5 * med for g in got))
                cell[recipe] = row
                rows.append(row)
            if len(cell) == 2:
                d, c = cell["default"], cell["combined"]
                for k in KEYS[:-1]:
                    gain = (d[k] - c[k]) * (1 if k in LOWER else -1)
                    c[f"gain_{k}"], c[f"z_{k}"] = gain, gain / (d[k + "_sd"] ** 2 / 3 + c[k + "_sd"] ** 2 / 3) ** 0.5
keys = ["model", "nfe", "solver", "recipe", "lr_scale", "seeds"] + [x for k in KEYS for x in (k, k + "_sd")] + ["fid50k_median", "fid50k_seeds", "blow_ups"]
keys += [f"{a}_{k}" for k in KEYS[:-1] for a in ("gain", "z")]
with open(E / "hparam_confirm.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
for r in rows:
    print(f"{r['model']:5s}N{r['nfe']} {r['solver']:9s}{r['recipe']:9s} FID {r['fid50k']:6.2f}±{r['fid50k_sd']:.2f} ({r['fid50k_seeds']}) top1 {100 * r['clip_top1']:.1f} top5 {100 * r['clip_top5']:.1f} "
          f"P {r['precision']:.3f} R {r['recall']:.3f} IS {r['inception_score']:.0f} blow {r['blow_ups']} F10k {r['fid10k']:.2f} MMD {r['heldout_mmd']:.2e} {r['train_gpu_s'] / 60:.0f}min"
          + (f" | z FID {r['z_fid50k']:+.1f} top1 {r['z_clip_top1']:+.1f} P {r['z_precision']:+.1f} R {r['z_recall']:+.1f} IS {r['z_inception_score']:+.1f}" if "z_fid50k" in r else ""))
for recipe in ("default", "combined"):
    g = [r for r in rows if r["recipe"] == recipe]
    if g:
        print(recipe, "blow-ups", sum(r["blow_ups"] for r in g), "of", 3 * len(g), "| mean seed sd of FID-50k", round(st.mean(r["fid50k_sd"] for r in g), 3))
print("missing", len(missing), missing[:6])
