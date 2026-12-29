"""Directive R part B readout (CPU), rules.md: training cost of our sampler, its base solver and the learned baselines of the main table, and the time of 50,000 samples at NFE 4.
Writes tracker/train_cost.csv. Cells still to be trained are printed."""
import csv
import json
import statistics as st
from pathlib import Path

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments")
E, Q, V2, TRAINING = M / "train_cost", M / "query_placement", M / "recipe_v2", M.parents[1] / "data/training"
NAMES = dict(sit="SiT-XL/2, ImageNet-256", flowdcn="FlowDCN-XL/2, ImageNet-256", edm2="EDM2-S, ImageNet-512")
H100 = "NVIDIA H100 80GB HBM3"
GAS = "GAS (Generalized Adversarial Solver, arXiv 2510.17699), p. 21, Table 14b (10k iterations, one H100)"
GITS = "GITS (arXiv 2405.11326), p. 8, Table 4 (total: warm-up trajectories at 60 NFE, cost matrix, dynamic programming at an NFE budget of 10)"
rows, missing = [], []


def add(quantity, method, model, nfe, status, gpu, seconds, source, seed="", row="run", gpus=1, note="", bound=""):
    rows.append(dict(quantity=quantity, method=method, model=model, nfe=nfe, row=row, seed=seed, status=status, gpu=gpu, gpus=gpus, bound=bound, gpu_seconds=seconds, gpu_hours="" if seconds == "" else seconds / 3600, source=source, note=note))


for model, name in NAMES.items():
    for method, arm, home in (("Ours, arm 3", "mmd_fixedafs_firstsum", Q), ("Ours, base solver S2", "mmd_s2_freeendpoint", V2)):
        for n in (3, 4, 5, 6, 8):
            got = {}
            for s in (123, 124, 125):
                p = home / f"controls/{model}_{n}steps_{arm}_seed{s}.json"
                if not p.exists():
                    if not (arm.startswith("mmd_fixed") and n == 8):  # arm 3 has no NFE 8 cell
                        missing.append(p.stem)
                    continue
                t = json.loads(p.read_text())["timing"]
                got.setdefault(t["gpu"], []).append(t["train_gpu_seconds"])
                add("training", method, name, n, "measured", t["gpu"], t["train_gpu_seconds"], str(p.relative_to(M.parents[1])), s, note="" if t["gpu"] == H100 else "not an H100: see the H100 timing row")
            for gpu, v in got.items():
                if len(v) == 3:
                    add("training", method, name, n, "measured", gpu, st.mean(v), "mean over seeds", row="mean")
                    add("training", method, name, n, "measured", gpu, st.stdev(v), "sd over seeds", row="sd")
    b = json.loads((TRAINING / model / ("bank10k.json" if model == "sit" else "bank5k.json")).read_text())
    solved = dict(sit=10000, flowdcn=3125, edm2=3000)[model]  # samples solved in that job: bank10k rows 2000-9999 + 2,000 held-out; rows 2000-4999 (+ 125 checked)
    add("teacher bank (once per model)", "Ours", name, "", "measured", H100, b["seconds"] * 5000 / solved, f"data/training/{model}", note=f"5,000 teacher samples, scaled from {solved} solved in {b['seconds']} s, features included")
for n in (3, 4, 5):
    p = E / f"controls/sit_{n}steps_mmd_fixedafs_firstsum_seed123_h100timing.json"
    if p.exists():
        t = json.loads(p.read_text())["timing"]
        assert t["gpu"] == H100, p
        add("training", "Ours, arm 3", NAMES["sit"], n, "measured", t["gpu"], t["train_gpu_seconds"], str(p.relative_to(M.parents[1])), 123, row="H100 timing run", note="timing only, never scored")
    else:
        missing.append(p.stem)
        add("training", "Ours, arm 3", NAMES["sit"], n, "pending", H100, "", "", 123, row="H100 timing run", note="job queued")
add("training", "DSS", "FlowDCN-B/2, ImageNet-256", "", "reported", "NVIDIA H20", 30 * 60 * 8, "DSS (arXiv 2505.21114), p. 6, Sec. 7: about 30 minutes on 8 x H20, 50,000 samples", gpus=8, bound="about", note="NFE not stated")
for model, folder in (("sit", "sit_xl2"), ("flowdcn", "flowdcn")):
    for n in (3, 4, 5, 6):
        p = M / f"{folder}/controlled/controls/dssgrid_{'sit' if model == 'sit' else 'fdcn'}_N{n}.json"
        c = json.loads(p.read_text())
        assert c["samples"] == 50080
        add("training", "DSS", NAMES[model], n, "measured", H100, c["train_gpu_s"], str(p.relative_to(M.parents[1])), 0, note="published recipe (50,080 samples, Lion, Euler-100 teacher) on the evaluated XL model; the main table's run")
for n, minutes in ((4, 185), (5, 210), (6, 245), (7, 270)):
    add("training", "GAS", "latent diffusion, ImageNet-256", n, "reported", "NVIDIA H100", minutes * 60, GAS, bound="about", note="10k iterations; Table 13b gives < 3 hours at NFE 4 (FID 6.06)")
for n in (3, 4, 5, 6):
    p = M / f"edm2_img512/gas/gas_A_N{n}.json"
    c = json.loads(p.read_text())
    assert c["step"] == 30000
    add("training", "GAS", NAMES["edm2"], n, "measured", H100, c["gpu_min"] * 60, str(p.relative_to(M.parents[1])), 0, note="30,000 iterations, 5,000 teacher samples not included; the main table's run")
for data, seconds in (("CIFAR-10", 32.78), ("FFHQ-64", 62.79), ("ImageNet-64", 85.07), ("LSUN Bedroom-256, latent", 639.78), ("LAION, Stable Diffusion 1.4", 901.62)):
    add("schedule search", "GITS", data, "", "reported", "NVIDIA A100", seconds, GITS, note="no training: one search gives the schedule; none of the paper's models is ours")
METHODS = dict(ours_arm3="Ours, arm 3", ours_s2="Ours, base solver S2", dss="DSS", gas="GAS", gits="GITS (iPNDM)", unipc3="UniPC-3")
for x in ("sit_ours_arm3", "sit_ours_s2", "sit_dss", "sit_unipc3", "edm2_ours_arm3", "edm2_ours_s2", "edm2_gas", "edm2_gits", "edm2_unipc3"):  # train_cost/submit.sh
    p, (model, key) = E / f"sampling/{x}.json", x.split("_", 1)
    method = METHODS[key]
    if not p.exists():
        missing.append(x)
        add("sampling, 50,000 samples", method, NAMES[model], 4, "pending", H100, "", "", note="job queued")
        continue
    t = json.loads(p.read_text())
    for what, s in (("sampling, 50,000 samples", t["sample_seconds"]), ("VAE decode, 50,000 samples", t["decode_seconds"])):
        add(what, method, NAMES[t["model"]], 4, "measured", t["gpu"], s, str(p.relative_to(M.parents[1])), note=f"batch {t['batch']}" + ("" if what[0] == "s" else f", scaled from {t['decode_timed_on']} samples" + ("; same VAE as the other methods, run through the official code path: the difference is the code path, not the method" if t["official"] else "")))
(E / "tracker").mkdir(exist_ok=True)
with open(E / "tracker/train_cost.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
for r in rows:
    if r["status"] == "pending":
        print("pending", r["quantity"], r["method"], r["model"], r["nfe"])
    elif r["row"] in ("mean", "H100 timing run") or r["method"] in ("DSS", "GAS", "GITS") or r["quantity"] != "training":
        print(f"{r['quantity'][:18]:18s} {r['method']:22s} {r['model']:30s} N{r['nfe']} {r['status']:9s} {r['gpu']:24s} {r['gpu_hours']:.2f} h")
print("missing", missing)
