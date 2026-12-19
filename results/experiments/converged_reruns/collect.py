"""Directive T 2d and R2 readout (CPU): per arm, model and NFE: FID-50k, FD-DINOv2, IS, CLIP top-1 / top-5 class accuracy, FID-10k (val
noise), held-out MMD and training-only GPU time per seed and mean; each arm against S2 (free endpoint) of the same cell: gain > 0 = the arm is better,
SE = sqrt(sd_S2^2/3 + sd_arm^2/3). Rules of rules.md (fixed before any score): the S4 freeze rule and the guidance gate.
Incomplete arms are listed, never averaged. Writes tracker/converged_reruns.csv and verdicts.json."""
import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from provenance import stamp  # noqa: E402

E = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/converged_reruns")
ARMS = ("s2_freeendpoint", "s4", "relaxedguidance", "s2_afs", "s2_afs_consistency", "s2_noise")
SEEDS, METRICS = (123, 124, 125), ("fid50k", "fd_dinov2", "inception_score", "clip_top1", "clip_top5", "fid10k", "heldout_mmd", "train_gpu_s")
HIGHER = ("inception_score", "clip_top1", "clip_top5")  # gain = arm - S2; the others S2 - arm
GAINS = METRICS[:-1]
rows, cells, missing = [], {}, []


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


for model in ("sit", "edm2"):
    for n in (3, 4, 5, 6, 8):
        for arm in ARMS:
            if (n == 8 and (model != "sit" or arm not in ("s2_freeendpoint", "s2_noise"))) or (arm == "s2_noise" and (model != "sit" or n < 6 or n == 5)):
                continue
            got = []
            for s in SEEDS:
                name = f"{model}_{n}steps_mmd_{arm}_seed{s}"
                c, f50, f10, h = read(E / f"controls/{name}.json"), read(E / f"scores/{name}_50k.json"), read(E / f"scores/{name}_val10k.json"), read(E / f"heldout/{name}.json")
                if not (c and f50 and f10 and h):
                    missing.append(name)
                    continue
                assert c["steps"] == 1500 and c["batch"] == 32 and "bf16_autocast" not in c["speed"] and c["timing"]["processes_on_gpu"] in (1, None), name
                got.append(dict(model=model, nfe=n, arm=arm, seed=s, steps=c["steps"], fid50k=f50["fid"], fd_dinov2=f50["fd_dinov2"], inception_score=f50.get("inception_score"), clip_top1=f50.get("clip_top1"), clip_top5=f50.get("clip_top5"), fid10k=f10["fid"],
                                heldout_mmd=h["heldout_mmd"], train_gpu_s=c["timing"]["train_gpu_seconds"], gpu=c["timing"]["gpu"],
                                method_version=c["method_version"], code_commit=c["code_commit"][:7]))
            rows += got
            if len(got) == 3:
                cells[(model, n, arm)] = m = dict(model=model, nfe=n, arm=arm, seed="mean", steps=1500)
                med = st.median(g["fid50k"] for g in got)
                for g in got:
                    g["blow_up"] = "yes" if g["fid50k"] > 1.5 * med else ""
                m["blow_up"] = sum(g["blow_up"] == "yes" for g in got) or ""
                for k in METRICS:
                    v = [g[k] for g in got]
                    if None not in v:  # IS on EDM2 and CLIP accuracy: scored from Directive R2 on (NFE 3 and 5)
                        m[k], m[k + "_sd"] = st.mean(v), st.stdev(v)
                b = cells.get((model, n, "s2_freeendpoint"))
                if b and arm != "s2_freeendpoint":
                    for k in (k for k in GAINS if k in m and k in b):
                        m[f"gain_{k}"] = (m[k] - b[k]) if k in HIGHER else (b[k] - m[k])
                        m[f"z_{k}"] = m[f"gain_{k}"] / (b[k + "_sd"] ** 2 / 3 + m[k + "_sd"] ** 2 / 3) ** 0.5
                rows.append(m)

verdicts = {}
four = [cells.get((m, n, "s4")) for m in ("sit", "edm2") for n in (4, 6)]
if all(four):
    beats, worse = sum(c["z_fid50k"] > 2 for c in four), sum(c["z_fid50k"] < -2 for c in four)
    verdicts["s4_freeze"] = dict(beats=beats, worse=worse, adopt_s4=beats >= 3 and worse == 0)
for m in ("sit", "edm2"):
    g = [cells.get((m, n, "relaxedguidance")) for n in (4, 6)]
    if all(g):
        verdicts[f"guidance_gate_{m}"] = dict(z_fid10k=[round(c["z_fid10k"], 2) for c in g], heldout_not_worse=[c["gain_heldout_mmd"] >= 0 for c in g],
                                              passes=all(c["z_fid10k"] > 2 and c["gain_heldout_mmd"] >= 0 for c in g))
(E / "verdicts.json").write_text(json.dumps(stamp(dict(verdicts=verdicts, missing=missing)), indent=1))
(E / "tracker").mkdir(exist_ok=True)
keys = ["model", "nfe", "arm", "seed", "steps"] + [x for k in METRICS for x in (k, k + "_sd")] + [f"{a}_{k}" for k in GAINS for a in ("gain", "z")] + ["blow_up", "gpu", "method_version", "code_commit"]
with open(E / "tracker/converged_reruns.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
for c in cells.values():
    print(f"{c['model']:5s}N{c['nfe']} {c['arm']:19s} FID50k {c['fid50k']:.2f}±{c['fid50k_sd']:.2f} FID10k {c['fid10k']:.2f}±{c['fid10k_sd']:.2f} "
          + (f"IS {c['inception_score']:.0f} top1 {100 * c['clip_top1']:.1f} top5 {100 * c['clip_top5']:.1f} " if "clip_top1" in c else "") + f"MMD {c['heldout_mmd']:.2e} train {c['train_gpu_s'] / 60:.0f}min" + (f" | vs S2: FID50k {c['gain_fid50k']:+.2f} (z {c['z_fid50k']:+.1f}) FID10k z {c['z_fid10k']:+.1f} MMD z {c['z_heldout_mmd']:+.1f}" if "z_fid50k" in c else "") + (f" | blow-ups {c['blow_up']}" if c["blow_up"] else ""))
print("missing", len(missing), missing[:6])
print(json.dumps(verdicts, indent=1))
