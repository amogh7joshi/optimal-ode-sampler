"""Directive R part A readout (CPU), rules.md: arm 3 trained with the MMD on DINOv2 features, CLIP features or raw latents. Writes tracker/feature_space.csv (one row per
run, mean and sd rows, seed-paired differences against DINOv2) and verdict.json. Incomplete cells are listed, never averaged."""
import csv
import json
import statistics as st
from pathlib import Path

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments")
E, V2 = M / "feature_space", M / "recipe_v2"
ARMS = {"1. DINOv2": ("dino", "mmd", M / "query_placement"), "2. CLIP": ("clip", "mmd-clip", E), "3. raw latents": ("latent", "mmd-latent", E)}
METRICS = dict(fid50k="fid", fd_dinov2="fd_dinov2", precision="precision", recall="recall", inception_score="inception_score", clip_top1="clip_top1", clip_top5="clip_top5")
RECIPE = dict(schedule="cosine", beta2=0.99, bank_size=5000, ema=0.99, lr_scale=1.0, clip=False, batch=64)
SEEDS, FID_RATIO, RECALL = (123, 124, 125), 1.10, 0.03

rows, missing, verdict = [], [], {}
for n in (4, 6):
    runs = {}
    for arm, (features, cost, home) in ARMS.items():
        for s in SEEDS:
            x = f"sit_{n}steps_{cost}_fixedafs_firstsum_seed{s}"
            f = [home / f"controls/{x}.json", home / f"scores/{x}_50k.json", home / f"heldout/{x}.json"]
            if not all(p.exists() for p in f):
                missing.append(x)
                continue
            c, sc, h = (json.loads(p.read_text()) for p in f)
            assert c["seed"] == s and c["steps"] == 750 and c.get("features", "dino") == features and c["first_step"] == "sum_free" and all(c["recipe"][k] == v for k, v in RECIPE.items()) and sc["n"] == 50000, x
            runs.setdefault(arm, []).append(dict(model="sit", nfe=n, training_features=arm, row="run", seed=s, **{k: sc[v] for k, v in METRICS.items()}, heldout_mmd_dino=h["heldout_mmd_new"],
                                                 train_gpu_s=c["timing"]["train_gpu_seconds"], gpu=c["timing"]["gpu"], control=str((home / f"controls/{x}.json").relative_to(M.parents[1]))))
    base = [json.loads((V2 / f"scores/sit_{n}steps_mmd_s2_freeendpoint_seed{s}_50k.json").read_text())["fid"] for s in SEEDS]
    for arm, got in runs.items():
        if len(got) < 3:
            continue
        med = st.median(g["fid50k"] for g in got)
        for g in got:
            g["blow_up"] = "yes" if g["fid50k"] > 1.5 * med else ""
        rows += got
        keys = (*METRICS, "heldout_mmd_dino", "train_gpu_s")
        rows += [dict(model="sit", nfe=n, training_features=arm, row=k, seed="", gpu=got[0]["gpu"], **{m: fn([g[m] for g in got]) for m in keys}) for k, fn in (("mean", st.mean), ("sd", st.stdev))]
        ref = runs.get("1. DINOv2", [])
        if arm == "1. DINOv2" or len(ref) < 3:
            continue
        d = {m: [g[m] - r[m] for g, r in zip(got, ref)] for m in (*METRICS, "heldout_mmd_dino")}
        rows += [dict(model="sit", nfe=n, training_features=arm, row="difference to DINOv2, same seed", seed=s, **{m: v[i] for m, v in d.items()}) for i, s in enumerate(SEEDS)]
        rows += [dict(model="sit", nfe=n, training_features=arm, row=f"difference to DINOv2, {k}", seed="", **{m: fn(v) for m, v in d.items()}) for k, fn in (("mean", st.mean), ("sd", st.stdev))]
        fid, fid1 = st.mean(g["fid50k"] for g in got), st.mean(r["fid50k"] for r in ref)
        verdict[f"{arm} N{n}"] = dict(fid=fid, fid_dino=fid1, ratio=fid / fid1, recall_difference=st.mean(d["recall"]), holds=fid <= FID_RATIO * fid1 and abs(st.mean(d["recall"])) <= RECALL,
                                      fid_s2_dino=st.mean(base), below_s2=fid < st.mean(base), blow_ups=sum(g["blow_up"] == "yes" for g in got))
(E / "tracker").mkdir(exist_ok=True)
with open(E / "tracker/feature_space.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader()
    w.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
(E / "verdict.json").write_text(json.dumps(dict(verdict=verdict, gains_hold=len(verdict) == 4 and all(v["holds"] for v in verdict.values()), missing=missing), indent=1))
for k, v in verdict.items():
    print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})
print("missing", missing)
