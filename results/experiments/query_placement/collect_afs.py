"""Directive N readout (CPU), rules.md: the arms of the first-step relaxation per model and NFE, all metrics, gain over S2, the questions Q1 / Q2 with z, learned tau, c and first
weight sum next to the fixed rule's values. Incomplete arms are listed, never averaged. Writes tracker/afs_generalization.csv and afs_verdicts.json."""
import csv
import json
import statistics as st
from pathlib import Path

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments")
E, V2 = M / "query_placement", M / "recipe_v2"
ARMS = dict(s2_freeendpoint="1. S2", fixedafs="2. fixed AFS", fixedafs_firstsum="3. fixed AFS + first sum free", queryplacement="4. learned tau and c", s2_afs="5. S2 + AFS (every sum free)",
            fullfirststep="6. learned tau, c and every sum")
METRICS = dict(fid50k="fid", recall="recall", precision="precision", inception_score="inception_score", clip_top1="clip_top1", clip_top5="clip_top5", fd_dinov2="fd_dinov2")
RECIPE = dict(schedule="cosine", beta2=0.99, bank_size=5000, ema=0.99, lr_scale=1.0, clip=False, batch=64)
QUESTIONS = {"Q1 tau and c on top of free sums (6 vs 5)": ("fullfirststep", "s2_afs"), "Q1 confounded: learned tau and c vs fixed rule (4 vs 2)": ("queryplacement", "fixedafs"),
             "Q2 first sum on top of fixed AFS (3 vs 2)": ("fixedafs_firstsum", "fixedafs"), "Q2 every sum on top of fixed AFS (5 vs 2)": ("s2_afs", "fixedafs"),
             "Q2 every sum on top of learned placement (6 vs 4)": ("fullfirststep", "queryplacement"), "first sum against every sum (3 vs 5)": ("fixedafs_firstsum", "s2_afs"),
             "full relaxation vs fixed AFS (6 vs 2)": ("fullfirststep", "fixedafs")}
SEEDS = (123, 124, 125)
t = lambda level: 1 / (1 + level)  # noqa: E731


def first_step(c, arm):
    """tau, c, the fixed rule's c at that tau, and the weight sum of the first state after the first call minus 1 - a / tau (0 = the fixed rule)."""
    a, B = c["a"] if "a" in c else c["denoiser_form"]["a"], c["B"] if "B" in c else c["denoiser_form"]["B"]
    if c.get("afs"):
        tau, scale, level, total = a[1], None, a[2], sum(B[2][1:])
    else:
        q = c.get("query", dict(tau=a[0], c=1.0))
        tau, scale, level, total = q["tau"], q["c"], a[1], sum(B[1])
    rule = (1 - t(tau)) / (1 - t(a[0]))
    return dict(tau=tau, c=rule if scale is None else scale, c_fixed_rule=rule, first_sum_minus_fixed_rule=total - (1 - level / tau))


rows, cell, missing = [], {}, []
for model in ("sit", "edm2", "flowdcn"):
    for n in (3, 4, 5, 6):
        for arm in ARMS:
            got = []
            for s in SEEDS:
                x, home = f"{model}_{n}steps_mmd_{arm}_seed{s}", V2 if arm.startswith("s2") else E
                f = [home / f"controls/{x}.json", home / f"scores/{x}_50k.json", home / f"heldout/{x}.json"]
                if not all(p.exists() for p in f):
                    missing.append(x)
                    continue
                c, sc, h = (json.loads(p.read_text()) for p in f)
                assert c["seed"] == s and c["steps"] == 750 and all(c["recipe"][k] == v for k, v in RECIPE.items()) and sc["n"] == 50000, x
                got.append(dict(model=model, nfe=n, arm=ARMS[arm], seed=s, **{k: sc[v] for k, v in METRICS.items()}, heldout_mmd=h["heldout_mmd"], train_gpu_s=c["timing"]["train_gpu_seconds"],
                                gpu=c["timing"]["gpu"], **first_step(c, arm)))
            if len(got) < 3:
                continue
            med = st.median(g["fid50k"] for g in got)
            for g in got:
                g["blow_up"] = "yes" if g["fid50k"] > 1.5 * med else ""
            m = dict(model=model, nfe=n, arm=ARMS[arm], seed="mean", gpu=got[0]["gpu"], blow_up=sum(g["blow_up"] == "yes" for g in got) or "")
            for k in (*METRICS, "heldout_mmd", "train_gpu_s"):
                m[k], m[k + "_sd"] = st.mean(g[k] for g in got), st.stdev(g[k] for g in got)
            cell[model, n, arm] = [g["fid50k"] for g in got]
            b = cell.get((model, n, "s2_freeendpoint"))
            if b and arm != "s2_freeendpoint":
                m["gain_over_s2"] = st.mean(b) - m["fid50k"]
                m["z_over_s2"] = m["gain_over_s2"] / ((st.variance(b) + m["fid50k_sd"] ** 2) / 3) ** 0.5
            rows += got + [m]
verdict = {}
for q, (a, b) in QUESTIONS.items():
    verdict[q] = {}
    for model in ("sit", "edm2", "flowdcn"):
        for n in (3, 4, 5, 6):
            x, y = cell.get((model, n, a)), cell.get((model, n, b))
            if x and y:
                d = st.mean(y) - st.mean(x)
                verdict[q][f"{model} N{n}"] = dict(gain=d, z=d / ((st.variance(x) + st.variance(y)) / 3) ** 0.5)
with open(E / "tracker/afs_generalization.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader()
    w.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
(E / "afs_verdicts.json").write_text(json.dumps(dict(verdict=verdict, missing=missing), indent=1))
for r in rows:
    if r["seed"] == "mean":
        g = [x for x in rows if x["seed"] != "mean" and (x["model"], x["nfe"], x["arm"]) == (r["model"], r["nfe"], r["arm"])]
        print(f"{r['model']} N{r['nfe']} {r['arm']:32s} FID {r['fid50k']:5.2f}±{r['fid50k_sd']:.2f} R {r['recall']:.3f} P {r['precision']:.3f} IS {r['inception_score']:.0f} top1 {100 * r['clip_top1']:.1f} MMD {r['heldout_mmd']:.2e}"
              + (f" | S2 {r['gain_over_s2']:+.2f} z {r['z_over_s2']:+.1f}" if "z_over_s2" in r else "") + " | tau " + "/".join(f"{x['tau']:.3g}" for x in g) + " c " + "/".join(f"{x['c']:.2f}({x['c_fixed_rule']:.2f})" for x in g)
              + " dsum " + "/".join(f"{x['first_sum_minus_fixed_rule']:+.2f}" for x in g) + (f" BLOW-UPS {r['blow_up']}" if r["blow_up"] else ""))
for q, v in verdict.items():
    print(q, " ".join(f"{k} {x['gain']:+.2f} (z {x['z']:+.1f})" for k, x in v.items()))
print("missing at NFE 4 and 6:", sum("_4steps" in x or "_6steps" in x for x in missing))
