"""Tracker CSVs of the todo_closeout items (CPU): tracker/c1_orth.csv ... tracker/c6_pixel.csv in the main checkout's
results/experiments/todo_closeout/. Per-seed rows plus a 'mean' row (sd over seeds) per group. Items whose inputs are missing are
skipped. C6 reads the option (b) relaxed AFHQv2 / FFHQ runs of results/experiments/pixel_gap/replicate (run by the pixel session)."""
import csv
import json
import statistics as st
from pathlib import Path

MAIN = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
E = MAIN / "results/experiments/todo_closeout"
T = E / "tracker"
REP = MAIN / "results/experiments/pixel_gap/replicate"


def write(name, rows, keys):
    T.mkdir(exist_ok=True)
    with open(T / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(name, len(rows), "rows")


def with_means(rows, group, values, seed="seed"):
    out, groups = [], {}
    for r in rows:
        groups.setdefault(tuple(r[g] for g in group), []).append(r)
    for key, rs in groups.items():
        out += rs
        m = dict(zip(group, key), **{seed: "mean"}, n_seeds=len(rs))
        for v in values:
            xs = [r[v] for r in rs if isinstance(r.get(v), (int, float))]
            if xs:
                m[v] = st.mean(xs)
                if len(xs) > 1:
                    m[v + "_sd"] = st.stdev(xs)
        out.append(m)
    return out


def c1():
    d = json.loads((E / "c1_orthogonality.json").read_text())
    rows = d["rows"]
    vals = ["norm_grad_mse", "se_grad_mse", "norm_grad_mmd", "se_grad_mmd", "cos", "rel_grad_mse", "rel_grad_mmd", "J_mse", "J_mmd"]
    rows = with_means(rows, ["optimum", "endpoint"], vals)
    for r in rows:
        r["abs_cos"] = abs(r["cos"]) if "cos" in r and r["seed"] != "mean" else r.get("abs_cos", "")
        r["random_abs_cos"] = 0.259 if r["endpoint"] == "free" else 0.273
    write("c1_orth", rows, ["optimum", "endpoint", "seed", "n_seeds", "norm_grad_mse", "se_grad_mse", "norm_grad_mmd", "se_grad_mmd", "cos",
                            "abs_cos", "random_abs_cos", "rel_grad_mse", "rel_grad_mmd", "J_mse", "J_mmd", "sigma_N", "source"])


def c2():
    p = E / "c2_endpoint_variance.json"
    if not p.exists():
        return
    rows = json.loads(p.read_text())["rows"]
    # diverged samplers (endpoint study: EDM2 NFE 32 all seeds, non-finite; SiT NFE 32 seed 124, samples blow up) are excluded
    rows = [r for r in rows if abs(r["missing"]) < 10 * r["var_ref"]]
    for r in rows:
        r["within_20pct"] = abs(r["ratio"] - 1) <= 0.2
    rows = with_means(rows, ["model", "nfe"], ["a_N", "endpoint", "missing", "se_missing", "ratio", "se_ratio", "var_ref", "var_S", "var_x", "cross_term"])
    for r in rows:
        if r["seed"] == "mean":
            r["within_20pct"] = abs(r["ratio"] - 1) <= 0.2
    write("c2_endvar", rows, ["model", "nfe", "seed", "n_seeds", "a_N", "endpoint", "missing", "se_missing", "ratio", "ratio_sd", "se_ratio",
                              "within_20pct", "var_ref", "var_S", "var_x", "cross_term", "scale_c", "control"])


def c3():
    p = E / "c3_noisy_blurry.json"
    if not p.exists():
        return
    res = json.loads(p.read_text())["results"]
    radii = (4, 8, 16, 32, 64, 96, 128)
    rows = []
    for key, r in res.items():
        row = dict(arm=r.get("arm", "teacher"), description=r.get("description", "teacher (Euler 250)"), seed=r.get("seed", ""),
                   sigma_N=r.get("sigma_N", ""), corr_z=r["corr_z"]["mean"], corr_resid_z=(r["corr_resid_z"] or {}).get("mean", ""),
                   paired_mse=r["paired_mse"], image_hf_ratio=r.get("image_hf_ratio", 1.0), latent_hf_ratio=r.get("latent_hf_ratio", 1.0),
                   image_hf_fraction=r["image_hf_fraction"], latent_hf_fraction=r["latent_hf_fraction"])
        t = res["teacher"]["image_radial"]
        row["image_hf_power_ratio"] = sum(r["image_radial"][65:]) / sum(t[65:])  # absolute power at r > 64 (mean over each ring), not a share
        row["image_total_power_ratio"] = sum(r["image_radial"][1:]) / sum(t[1:])  # r >= 1; ~90% of it at r <= 3
        for q in radii:
            row[f"power_ratio_r{q}"] = r["image_radial_ratio"][q] if "image_radial_ratio" in r else 1.0
        rows.append(row)
    rows = rows[:1] + with_means(rows[1:], ["arm", "description"], ["sigma_N", "corr_z", "corr_resid_z", "paired_mse", "image_hf_ratio",
                                                                      "latent_hf_ratio", "image_hf_power_ratio", "image_total_power_ratio"] + [f"power_ratio_r{q}" for q in radii])
    write("c3_noisy", rows, ["arm", "description", "seed", "n_seeds", "sigma_N", "corr_z", "corr_z_sd", "corr_resid_z", "paired_mse",
                             "image_hf_ratio", "image_hf_ratio_sd", "image_hf_power_ratio", "image_hf_power_ratio_sd", "image_total_power_ratio", "latent_hf_ratio"]
          + [f"power_ratio_r{q}" for q in radii])


def c4():
    rows, floor = [], None
    for ep in ("free", "fixed"):
        p = E / f"c4_precision_recall_{ep}.json"
        if p.exists():
            d = json.loads(p.read_text())
            rows += d["rows"]
            floor = d["floor_reference_half_vs_half"]
    if not rows:
        return
    rows = with_means(rows, ["cost", "endpoint"], ["precision", "recall", "fid50k", "fd_dinov2_50k", "sigma_N"])
    rows.append(dict(cost="reference half vs half (floor)", endpoint="", seed="", precision=floor["precision"], recall=floor["recall"]))
    write("c4_precrec", rows, ["cost", "endpoint", "seed", "n_seeds", "precision", "precision_sd", "recall", "recall_sd", "fid50k", "fid50k_sd",
                               "fd_dinov2_50k", "sigma_N", "control"])


def c5():
    p = E / "c5_psnr.json"
    if not p.exists():
        return
    rows = with_means(json.loads(p.read_text())["rows"], ["space", "cost"], ["pixel_psnr", "latent_psnr", "latent_mse", "bns_loss", "fid50k", "fd_dinov2_50k", "sigma_N"])
    write("c5_bns", rows, ["space", "cost", "seed", "n_seeds", "pixel_psnr", "pixel_psnr_sd", "latent_psnr", "latent_mse", "fid50k", "fid50k_sd",
                           "fd_dinov2_50k", "sigma_N", "control"])


def c6():
    rows = []
    for ds in ("afhqv2", "ffhq"):
        for s in (123, 124, 125):
            f50, f10 = REP / f"scores/{ds}_Bb_N4_s{s}_50k.json", REP / f"scores/{ds}_Bb_N4_s{s}_val10k.json"
            if not f50.exists():
                continue
            d = json.loads(f50.read_text())
            r = dict(dataset=ds, nfe=4, arm="relaxed (free s, free rows, signed a_N, AFS), energy distance on DINOv2", seed=s,
                     fid50k=d["fid"], fd_dinov2_50k=d.get("fd_dinov2"), score_file=str(f50.relative_to(MAIN)))
            if f10.exists():
                r["fid10k_val"] = json.loads(f10.read_text())["fid"]
            rows.append(r)
    if not rows:
        return
    rows = with_means(rows, ["dataset", "nfe", "arm"], ["fid50k", "fd_dinov2_50k", "fid10k_val"])
    ref = {r["dataset"]: r for r in csv.DictReader(open(REP / "pixel_table.csv")) if r["nfe"] == "4"}
    for r in rows:
        t = ref.get(r["dataset"])
        if t and r["seed"] == "mean":
            r.update(ours_old=t["ours_old"], gas=t["gas"], gs=t["gs"], ipndm_afs=t["ipndm_afs"])
            old, gas = float(t["ours_old"]), float(t["gas"])
            r["share_of_old_gap_closed"] = (old - r["fid50k"]) / (old - gas)
    write("c6_pixel", rows, ["dataset", "nfe", "arm", "seed", "n_seeds", "fid50k", "fid50k_sd", "fd_dinov2_50k", "fid10k_val", "ours_old", "gas", "gs",
                             "ipndm_afs", "share_of_old_gap_closed", "score_file"])


if __name__ == "__main__":
    for f in (c1, c2, c3, c4, c5, c6):
        f()
