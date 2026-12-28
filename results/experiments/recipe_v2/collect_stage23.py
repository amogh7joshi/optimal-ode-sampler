"""Directive F Stages 2 and 3 readout (CPU), rules.md. Writes tracker/cost_v2.csv, tracker/cfg_v2.csv and stage23.json. Incomplete arms are listed, never averaged."""
import csv
import json
import statistics as st
from pathlib import Path

E = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/recipe_v2")
SEEDS = (123, 124, 125)
METRICS = dict(fid50k="fid", clip_top1="clip_top1", clip_top5="clip_top5", precision="precision", recall="recall", inception_score="inception_score", fd_dinov2="fd_dinov2")
LABEL = dict(mmd_s2_freeendpoint=("MMD", "S2", "free"), mmd_s2_fixedendpoint=("MMD", "S2", "fixed"), latentmse_s2_freeendpoint=("paired MSE", "S2", "free"),
             latentmse_s2_fixedendpoint=("paired MSE", "S2", "fixed"), bnsloss_s2_freeendpoint=("BNS loss", "S2", "free"), bnsloss_s4=("BNS loss", "S4", "free"), mmd_s4=("MMD", "S4", "free"))
RECIPE = dict(schedule="cosine", beta2=0.99, ema=0.99, lr_scale=1.0, clip=False, batch=64)
read = lambda p: json.loads(p.read_text()) if p.exists() else None  # noqa: E731
psnr = {(r["arm"], r["seed"]): r for r in (read(E / "psnr_stage2.json") or dict(rows=[]))["rows"]}


def agg(got, keys):
    out = {}
    for k in keys:
        v = [g[k] for g in got if g.get(k) not in (None, "")]
        if len(v) == 3:
            out[k], out[k + "_sd"] = st.mean(v), st.stdev(v)
    return out


def contrast(a, b):
    """a - b of two 3-seed cells, with z."""
    d = st.mean(a) - st.mean(b)
    return dict(diff=d, var=(st.variance(a) + st.variance(b)) / 3, z=d / ((st.variance(a) + st.variance(b)) / 3) ** 0.5)


rows, fid, missing = [], {}, []
for model in ("sit", "edm2"):
    for n in (4, 6):
        for arm, (cost, space, end) in LABEL.items():
            if (cost == "BNS loss" or space == "S4") and (model, n) != ("sit", 4):
                continue
            got = []
            for s in SEEDS:
                x = f"{model}_{n}steps_{arm}_seed{s}"
                c, sc, h = read(E / f"controls/{x}.json"), read(E / f"scores/{x}_50k.json"), read(E / f"heldout/{x}.json")
                if not (c and sc and h):
                    missing.append(x)
                    continue
                assert c["steps"] == 750 and c["seed"] == s and all(c["recipe"][k] == v for k, v in RECIPE.items()) and sc["n"] == 50000, x
                p = psnr.get((arm, s), {}) if (model, n) == ("sit", 4) else {}
                got.append(dict(model=model, nfe=n, cost=cost, space=space, endpoint=end, seed=s, **{k: sc[v] for k, v in METRICS.items()}, heldout_mmd=h["heldout_mmd"],
                                sigma_N=1 / c["velocity_form"]["t"][-1] - 1, pixel_psnr=p.get("pixel_psnr", ""), latent_psnr=p.get("latent_psnr", ""), latent_mse=p.get("latent_mse", ""),
                                train_gpu_s=c["timing"]["train_gpu_seconds"], gpu=c["timing"]["gpu"]))
            if len(got) == 3:
                med = st.median(g["fid50k"] for g in got)
                for g in got:
                    g["blow_up"] = "yes" if g["fid50k"] > 1.5 * med else ""
                fid[model, n, arm] = [g["fid50k"] for g in got]
                rows += got + [dict(model=model, nfe=n, cost=cost, space=space, endpoint=end, seed="mean", gpu=got[0]["gpu"], blow_up=sum(g["blow_up"] == "yes" for g in got) or "",
                                    **agg(got, (*METRICS, "heldout_mmd", "sigma_N", "pixel_psnr", "latent_psnr", "latent_mse", "train_gpu_s")))]
claims = {}
for model in ("sit", "edm2"):
    for n in (4, 6):
        f = {a: fid.get((model, n, a)) for a in ("mmd_s2_freeendpoint", "mmd_s2_fixedendpoint", "latentmse_s2_freeendpoint", "latentmse_s2_fixedendpoint")}
        if None in f.values():
            continue
        mse, mmd = contrast(f["latentmse_s2_freeendpoint"], f["latentmse_s2_fixedendpoint"]), contrast(f["mmd_s2_freeendpoint"], f["mmd_s2_fixedendpoint"])
        inter = dict(diff=mse["diff"] - mmd["diff"], z=(mse["diff"] - mmd["diff"]) / (mse["var"] + mmd["var"]) ** 0.5)
        c2 = contrast(f["latentmse_s2_fixedendpoint"], f["mmd_s2_fixedendpoint"])
        claims[f"{model} N{n}"] = dict(free_minus_fixed_mse=mse, free_minus_fixed_mmd=mmd, interaction=inter, c3_supported=inter["diff"] > 0 and inter["z"] > 2 and mse["z"] > 2 and mse["diff"] > 0,
                                       mse_minus_mmd_fixed=c2, c2_supported=c2["z"] > 2)

transfer, trows = {}, []
for n in (4, 6):
    F = {}
    for train, name in (("1.375", "sit"), ("2.0", "sitcfg2p0")):
        for ev in ("1.375", "2.0"):
            x = lambda s: f"{name}_{n}steps_mmd_s2_freeendpoint_seed{s}"  # noqa: E731, B023
            got = [read(E / f"scores/{x(s)}{'' if (train, ev) == ('1.375', '1.375') else f'_at{ev}'}_50k.json") for s in SEEDS]
            if None in got:
                missing.append(f"transfer N{n} trained {train} at {ev}")
                continue
            F[train, ev] = [g["fid"] for g in got]
            each = [dict(nfe=n, train_cfg=train, eval_cfg=ev, seed=s, **{k: g[v] for k, v in METRICS.items()}) for s, g in zip(SEEDS, got)]
            trows += each + [dict(nfe=n, train_cfg=train, eval_cfg=ev, seed="mean", **agg(each, METRICS))]
    if len(F) == 4:
        for ev, other in (("1.375", "2.0"), ("2.0", "1.375")):
            d = [a - b for a, b in zip(F[other, ev], F[ev, ev])]
            m, se = st.mean(d), st.stdev(d) / 3 ** 0.5
            transfer[f"N{n} at {ev}"] = dict(penalty=m, se=se, relative=m / st.mean(F[ev, ev]), per_seed=d, transfers=abs(m) < 0.05 * st.mean(F[ev, ev]))
            trows.append(dict(nfe=n, train_cfg=f"{other} minus {ev}", eval_cfg=ev, seed="paired difference", fid50k=m, fid50k_se=se))
for name, table in (("cost_v2", rows), ("cfg_v2", trows)):
    if table:
        with open(E / f"tracker/{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(dict.fromkeys(k for r in table for k in r)))
            w.writeheader()
            w.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in table)
(E / "stage23.json").write_text(json.dumps(dict(claims=claims, transfer=transfer, missing=missing), indent=1))
for r in rows:
    if r["seed"] == "mean":
        print(f"{r['model']} N{r['nfe']} {r['cost']:10s} {r['space']} {r['endpoint']:5s} FID {r['fid50k']:.2f}±{r['fid50k_sd']:.2f} P {r['precision']:.3f} R {r['recall']:.3f} IS {r['inception_score']:.0f} top1 {100*r['clip_top1']:.1f} FD {r['fd_dinov2']:.0f} MMD {r['heldout_mmd']:.2e} sigma_N {r['sigma_N']:.3g}"
              + (f" PSNR pix {r['pixel_psnr']:.2f} lat {r['latent_psnr']:.2f}" if "pixel_psnr" in r else "") + f" {r['train_gpu_s']/60:.0f}min")
for k, c in claims.items():
    print(k, "free-fixed MSE %+.2f (z %+.1f) MMD %+.2f (z %+.1f) interaction %+.2f (z %+.1f) C3 %s | MSE-MMD fixed %+.2f (z %+.1f) C2 %s" % (*(c[a][b] for a in ("free_minus_fixed_mse", "free_minus_fixed_mmd", "interaction") for b in ("diff", "z")), c["c3_supported"], c["mse_minus_mmd_fixed"]["diff"], c["mse_minus_mmd_fixed"]["z"], c["c2_supported"]))
print(json.dumps(transfer, indent=1))
print("missing", len(missing), missing[:12])
