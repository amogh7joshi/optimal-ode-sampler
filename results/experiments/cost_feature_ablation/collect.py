"""Collect the cost-class / feature-space ablation into results.csv, tables.md and summary.json. Run from the repo root.

python results/experiments/cost_feature_ablation/collect.py

train_GPU_min = training wall time (control train_seconds; reused runs without it: the backbone budget, SiT 30 / EDM2 25 min)
+ for paired costs (A3, A4) the one-time teacher solves of the 1000 training noises (teacher_time.json) + A3's teacher-feature
pass (ref_feature_seconds). teacher_bank_min = the one-time 2000-sample teacher bank (reference target, unpaired), not in
train_GPU_min. Held-out values: heldout.py on test[:1000]. Contamination: DINOv2-trained -> FD-DINOv2 contaminated (FID
honest); Inception-trained -> FID contaminated (FD-DINOv2 honest); CLIP -> neither.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

E = Path("results/experiments/cost_feature_ablation")
C, D = Path("results/experiments/cfg_ablation"), Path("results/experiments/endpoint")
SEEDS = (123, 124, 125)
MODELS = dict(sit="sit_cfg1.375", edm2="edm2")
BUDGET = dict(sit=30, edm2=25)
TT = json.loads((E / "teacher_time.json").read_text())
TEACH = dict(sit=TT["sit_cfg1.375"], edm2=TT["edm2_guid-fid_w1.4"])
COSTS = dict(A1="mmd", A2="energy", A3="feat_paired", A4="mse")
HELD = dict(A1="mmd_dino_reference", A2="energy_dino_reference", A3="feat_paired_dino", A4="mse")
CONTAM = dict(dino="FD-DINOv2 contaminated (FID honest)", inception="FID contaminated (FD-DINOv2 honest)", clip="none")


def paths(m: str, part: str, cost: str, f: str, t: str, ep: str, n: int, s: int) -> tuple[Path, Path, Path, bool]:
    """(control, score, heldout, reused)."""
    if (part == "A" and cost == "A1") or (part == "B" and f == "dino" and t == "reference"):
        if m == "sit":
            nm = f"g1.375_N{n}_mmd_{ep}_s{s}"
            return C / "controls" / f"{nm}.json", C / "scores" / f"{nm}_at1.375.json", E / "heldout" / f"reused_sit_{nm}.json", True
        nm = f"edm2_N{n}_s{s}_{'A1' if ep == 'free' else 'A2'}"
        return D / "controls" / f"{nm}.json", D / "scores" / f"{nm}_50k.json", E / "heldout" / f"reused_{nm}.json", True
    if cost == "A4" and m == "sit":
        nm = f"g1.375_N{n}_mse_{ep}_s{s}"
        return C / "controls" / f"{nm}.json", C / "scores" / f"{nm}_at1.375.json", E / "heldout" / f"reused_sit_{nm}.json", True
    nm = f"{m}_N{n}_{COSTS[cost]}_{ep}_s{s}" if part == "A" else f"{m}_N{n}_mmd_{f}_{t}_s{s}"
    return E / "controls" / f"{nm}.json", E / "scores" / f"{nm}_50k.json", E / "heldout" / f"{nm}.json", False


def load(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def row(m, part, cost, f, t, ep, n, s):
    cp, sp, hp, reused = paths(m, part, cost, f, t, ep, n, s)
    ctl, sc, ho = load(cp), load(sp), load(hp)
    tN = ctl["velocity_form"]["t"][-1] if ctl else math.nan
    train = ctl.get("train_seconds", 60 * BUDGET[m]) / 60
    if cost in ("A3", "A4"):
        train += (TEACH[m]["calib_1000_per_noise_refs_s"] + ctl.get("ref_feature_seconds", 0)) / 60
    held_key = HELD[cost] if part == "A" else f"mmd_{f}_{t}"
    return dict(model=m, part=part, cost=f"{cost} {COSTS[cost]}", features=f, target=t, endpoint=ep, nfe=n, seed=s,
                sigma_N=(1 - tN) / tN, FID_50k=sc.get("fid", math.nan), FD_DINOv2=sc.get("fd_dinov2", math.nan),
                heldout_cost=ho.get(held_key, math.nan), heldout_MMD=ho.get("mmd_dino_reference", math.nan), train_GPU_min=round(train, 1),
                teacher_bank_min=round(TEACH[m]["bank_2000_s"] / 60, 1) if t == "reference" and cost in ("A1", "A2") else 0.0,
                steps=ctl.get("steps", math.nan), heldout_key=held_key, contamination=CONTAM[f], reused=reused, control=str(cp))


rows = []
for m in MODELS:
    for cost in COSTS:
        for ep in ("fixed", "free"):
            rows += [row(m, "A", cost, "dino", "reference", ep, 4, s) for s in SEEDS]
    for f, t in (("dino", "reference"), ("inception", "reference"), ("clip", "reference"), ("dino", "data"), ("inception", "data")):
        for n in (4, 6):
            rows += [row(m, "B", "A1", f, t, "free", n, s) for s in SEEDS]
cols = list(rows[0])
with open(E / "results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, cols)
    w.writeheader()
    w.writerows(rows)


def sel(**kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def ms(v, fmt="{:.2f}"):
    v = np.array([x for x in v if not math.isnan(x)])
    return "n/a" if not len(v) else (fmt.format(v.mean()) + " ± " + fmt.format(v.std(ddof=1)) if len(v) > 1 else fmt.format(v[0])) + ("" if len(v) == 3 else f" (n={len(v)})")


def stat(v):
    v = np.array([x for x in v if not math.isnan(x)])
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else math.nan


euler = {f"{m}_N{n}": load(E / "scores" / f"euler_{m}_N{n}_50k.json") for m in MODELS for n in (4, 6)}
out = ["# Cost-class and feature-space ablation", "", "mean ± sd over seeds 123-125; held-out on test[:1000]; see collect.py for definitions.", ""]
summary = {}
for m in MODELS:
    out += [f"## Table A ({m}, NFE 4, DINOv2 features, teacher target)", "",
            "| cost | endpoint | sigma_N | FID-50k | FD-DINOv2 | held-out training cost | held-out MMD (A1) | train GPU-min | free - fixed FID |",
            "|---|---|---|---|---|---|---|---|---|"]
    for cost in COSTS:
        fx, fr = (sel(model=m, part="A", cost=f"{cost} {COSTS[cost]}", endpoint=ep) for ep in ("fixed", "free"))
        diff = [b["FID_50k"] - a["FID_50k"] for a, b in zip(fx, fr)]
        summary[f"{m}_{cost}"] = dict(sigma_free=stat([r["sigma_N"] for r in fr]), fid_fixed=stat([r["FID_50k"] for r in fx]),
                                      fid_free=stat([r["FID_50k"] for r in fr]), free_minus_fixed=stat(diff))
        for ep, rs in (("fixed", fx), ("free", fr)):
            out.append(f"| {cost} {COSTS[cost]} | {ep} | {ms([r['sigma_N'] for r in rs], '{:.3g}')} | {ms([r['FID_50k'] for r in rs])} | "
                       f"{ms([r['FD_DINOv2'] for r in rs], '{:.1f}')} | {ms([r['heldout_cost'] for r in rs], '{:.3g}')} | "
                       f"{ms([r['heldout_MMD'] for r in rs], '{:.3g}')} | {ms([r['train_GPU_min'] for r in rs], '{:.1f}')} | "
                       + (ms(diff) if ep == "free" else "") + " |")
    out.append("")
    for n in (4, 6):
        e = euler[f"{m}_N{n}"]
        out += [f"## Table B ({m}, NFE {n}, MMD cubic, free endpoint)", "",
                f"Euler baseline (untrained, same NFE): FID {e.get('fid', math.nan):.2f}, FD-DINOv2 {e.get('fd_dinov2', math.nan):.1f}", "",
                "| features | target | sigma_N | FID-50k | FD-DINOv2 | held-out training MMD | held-out MMD (DINO, teacher) | contamination |",
                "|---|---|---|---|---|---|---|---|"]
        for f, t in (("dino", "reference"), ("inception", "reference"), ("clip", "reference"), ("dino", "data"), ("inception", "data")):
            rs = sel(model=m, part="B", features=f, target=t, nfe=n)
            summary[f"{m}_N{n}_{f}_{t}"] = dict(fid=stat([r["FID_50k"] for r in rs]), fd=stat([r["FD_DINOv2"] for r in rs]))
            out.append(f"| {f} | {t} | {ms([r['sigma_N'] for r in rs], '{:.3g}')} | {ms([r['FID_50k'] for r in rs])} | "
                       f"{ms([r['FD_DINOv2'] for r in rs], '{:.1f}')} | {ms([r['heldout_cost'] for r in rs], '{:.3g}')} | "
                       f"{ms([r['heldout_MMD'] for r in rs], '{:.3g}')} | {CONTAM[f]} |")
        summary[f"{m}_N{n}_euler"] = dict(fid=e.get("fid"), fd=e.get("fd_dinov2"))
        out.append("")
(E / "tables.md").write_text("\n".join(out))
(E / "summary.json").write_text(json.dumps(summary, indent=1))
print("\n".join(out))

# tracker_summary.csv: one row per cell (mean / sd over seeds) for the tracker's Experiments section.
trk = []
cells = sorted({(r["model"], r["part"], r["cost"], r["features"], r["target"], r["endpoint"], r["nfe"]) for r in rows},
               key=lambda c: (c[0], c[1], c[2], ["dino", "inception", "clip"].index(c[3]), c[4] != "reference", c[5], c[6]))
for m, part, cost, f, t, ep, n in cells:
    rs = sel(model=m, part=part, cost=cost, features=f, target=t, endpoint=ep, nfe=n)
    d = dict(key=f"{m}|{part}|{cost.split()[0]}|{f}|{t}|{ep}|{n}", model=m, part=part, cost=cost.split()[0], cost_name=cost.split()[1],
             features=f, target=t, endpoint=ep, nfe=n, n_seeds=sum(not math.isnan(r["FID_50k"]) for r in rs),
             reused=all(r["reused"] for r in rs), contamination=CONTAM[f])
    for fld, out_f in (("sigma_N", "sigma"), ("FID_50k", "fid"), ("FD_DINOv2", "fd"), ("heldout_cost", "held"), ("heldout_MMD", "held_mmd"), ("train_GPU_min", "gpu_min")):
        mu, sd = stat([r[fld] for r in rs])
        d[out_f], d[out_f + "_sd"] = mu, sd
    d["fid_seeds"] = " / ".join(f"{r['FID_50k']:.2f}" for r in rs)
    if part == "A" and ep == "free":
        fx = sel(model=m, part="A", cost=cost, endpoint="fixed")
        d["free_minus_fixed"], d["free_minus_fixed_sd"] = stat([b["FID_50k"] - a["FID_50k"] for a, b in zip(fx, rs)])
    trk.append(d)
for m in MODELS:
    for n in (4, 6):
        e = euler[f"{m}_N{n}"]
        trk.append(dict(key=f"{m}|ref|euler|-|-|-|{n}", model=m, part="ref", cost="euler", cost_name="Euler (untrained)", features="", target="",
                        endpoint="", nfe=n, n_seeds=1 if e else 0, reused=False, contamination="", fid=e.get("fid", math.nan), fd=e.get("fd_dinov2", math.nan)))
cols = sorted({k for d in trk for k in d}, key=lambda k: list(trk[0]).index(k) if k in trk[0] else 99)
with open(E / "tracker_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, cols)
    w.writeheader()
    for d in trk:
        w.writerow({k: ("" if isinstance(v, float) and math.isnan(v) else (f"{v:.6g}" if isinstance(v, float) else v)) for k, v in d.items()})
