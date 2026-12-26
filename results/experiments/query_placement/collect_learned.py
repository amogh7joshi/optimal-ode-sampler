"""I2 readout of Directive I (CPU), rules.md: learned query placement and free row sums (each alone) against S2 and S2 + AFS of Stage 1; full metric set, per
seed and mean; the learned tau and c. Incomplete cells are listed, never averaged. Writes tracker/query_learned.csv and learned_verdicts.json."""
import csv
import json
import statistics as st
from pathlib import Path

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments")
E, V2 = M / "query_placement", M / "recipe_v2"
ARMS = dict(s2_freeendpoint="S2", s2_afs="S2 + AFS", queryplacement="query placement", freerowsums="free row sums")
METRICS = dict(fid50k="fid", clip_top1="clip_top1", clip_top5="clip_top5", precision="precision", recall="recall", inception_score="inception_score", fd_dinov2="fd_dinov2")
LOWER, SEEDS = ("fid50k", "fd_dinov2", "heldout_mmd"), (123, 124, 125)
KEYS = (*METRICS, "heldout_mmd", "train_gpu_s")
RECIPE = dict(schedule="cosine", beta2=0.99, bank_size=5000, ema=0.99, lr_scale=1.0, clip=False, batch=64)


def run(model, n, arm, seed):
    x, home = f"{model}_{n}steps_mmd_{arm}_seed{seed}", V2 if arm.startswith("s2") else E
    files = [home / f"controls/{x}.json", home / f"scores/{x}_50k.json", home / f"heldout/{x}.json"]
    if not all(f.exists() for f in files):
        return None
    c, s, h = (json.loads(f.read_text()) for f in files)
    assert c["seed"] == seed and c["steps"] == 750 and all(c["recipe"][k] == v for k, v in RECIPE.items()) and s["n"] == 50000, x
    q = c.get("query", {})
    slack = max(abs(sum(r) - (1 - a / c["a"][0])) for r, a in zip(c["B"][1:], c["a"][1:])) if arm == "freerowsums" else ""
    params = n + n * (n - 1) // 2 + dict(s2_freeendpoint=0, s2_afs=n + 1, queryplacement=2, freerowsums=n)[arm]
    return dict(model=model, nfe=n, arm=ARMS[arm], seed=seed, **{k: s[v] for k, v in METRICS.items()}, heldout_mmd=h["heldout_mmd"], train_gpu_s=c["timing"]["train_gpu_seconds"],
                gpu=c["timing"]["gpu"], learned_parameters=params, tau=q.get("tau", c["a"][1] if arm == "s2_afs" else ""), c=q.get("c", ""), row_sum_slack_max=slack)


rows, cell, missing = [], {}, []
for model in ("sit", "edm2"):
    for n in (3, 4, 5, 6):
        for arm in ARMS:
            got = [run(model, n, arm, s) for s in SEEDS]
            if None in got:
                if n in (4, 6):
                    missing += [f"{model} N{n} {arm} {s}" for s, g in zip(SEEDS, got) if g is None]
                continue
            med = st.median(g["fid50k"] for g in got)
            for g in got:
                g["blow_up"] = "yes" if g["fid50k"] > 1.5 * med else ""
            m = dict(model=model, nfe=n, arm=ARMS[arm], seed="mean", gpu=got[0]["gpu"], learned_parameters=got[0]["learned_parameters"], blow_up=sum(g["blow_up"] == "yes" for g in got) or "")
            for k in KEYS:
                m[k], m[k + "_sd"] = st.mean(g[k] for g in got), st.stdev(g[k] for g in got)
            for ref, tag in (("s2_freeendpoint", "s2"), ("s2_afs", "afs")):
                b = cell.get((model, n, ref))
                if b and arm not in ("s2_freeendpoint", ref):
                    for k in KEYS[:-1]:
                        d = (b[k] - m[k]) * (1 if k in LOWER else -1)
                        m[f"gain_{k}_vs_{tag}"], m[f"z_{k}_vs_{tag}"] = d, d / ((b[k + "_sd"] ** 2 + m[k + "_sd"] ** 2) / 3) ** 0.5
            cell[model, n, arm] = m
            rows += got + [m]
new = [(m, n) for m, n, a in cell if a == "queryplacement"]
rows = [r for r in rows if (r["model"], r["nfe"]) in new or r["arm"] in ("query placement", "free row sums")]
verdict = dict(missing=missing)
for arm in ("queryplacement", "freerowsums"):
    v = {f"{m} N{n}": dict(diff=cell[m, n, arm]["gain_fid50k_vs_afs"], z=cell[m, n, arm]["z_fid50k_vs_afs"]) for m, n, a in cell if a == arm}
    for x in v.values():
        x["verdict"] = "beats" if x["z"] > 2 else "worse" if x["z"] < -2 else "matches"
    verdict[arm] = dict(cells=v, passes=sum(x["verdict"] != "worse" for k, x in v.items() if k[-1] in "46") >= 3, complete=sum(k[-1] in "46" for k in v) == 4)
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(E / "tracker/query_learned.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys)
    w.writeheader()
    w.writerows({k: f"{x:.5g}" if isinstance(x, float) else x for k, x in r.items()} for r in rows)
(E / "learned_verdicts.json").write_text(json.dumps(verdict, indent=1))
for (m, n, a), r in cell.items():
    if (m, n) not in new:
        continue
    print(f"{m} N{n} {r['arm']:16s} FID {r['fid50k']:.2f}±{r['fid50k_sd']:.2f} top1 {100*r['clip_top1']:.1f} top5 {100*r['clip_top5']:.1f} P {r['precision']:.3f} R {r['recall']:.3f} IS {r['inception_score']:.0f} FD {r['fd_dinov2']:.0f} MMD {r['heldout_mmd']:.2e} {r['train_gpu_s']/60:.0f}min"
          + (f" | S2 {r['gain_fid50k_vs_s2']:+.2f} z {r['z_fid50k_vs_s2']:+.1f}" if "z_fid50k_vs_s2" in r else "") + (f" | AFS {r['gain_fid50k_vs_afs']:+.2f} z {r['z_fid50k_vs_afs']:+.1f}" if "z_fid50k_vs_afs" in r else "") + (f" blow {r['blow_up']}" if r["blow_up"] else ""))
for r in rows:
    if r["seed"] != "mean" and r["arm"] != "S2":
        print(r["model"], r["nfe"], r["arm"], r["seed"], f"FID {r['fid50k']:.2f}", *(f"{k} {r[k]:.3g}" for k in ("tau", "c", "row_sum_slack_max") if r[k] != ""))
print(json.dumps(verdict, indent=1))
