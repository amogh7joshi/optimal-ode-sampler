"""Directive T 2b readout (CPU): per calibration run and c in {2, 1.5, 1}: first-trigger step (or NOT CONVERGED at the cap),
FID-10k (val noise), held-out MMD (test[:1000], precise path), training-only GPU seconds to that step (pro rata of the run's
GPU clock), check GPU seconds; plus the old wall-clock runs (endpoint study A1) for comparison, and the ratio history summary.
Writes tracker/stop_calibration.csv."""
import csv
import json
import statistics as st
from pathlib import Path

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
E = M / "results/experiments/stop_rule"
rows = []
for model in ("sit", "edm2"):
    for n in (4, 6):
        for s in (123, 124, 125):
            name = f"{model}_{n}steps_mmd_s2_freeendpoint_stopc1_seed{s}"
            d = json.loads((E / f"controls/{name}.json").read_text())
            stop, tm = d["stop"], d["timing"]
            ratios = [h["ratio"] for h in stop["history"]]
            per_step = tm["train_gpu_seconds"] / stop["steps"]
            for c, suffix in (("2", "_c2"), ("1.5", "_c1.5"), ("1", "")):
                trig = stop["triggered"].get(c if c != "1" else "1.0") if c != "1" else stop["triggered"].get("1.0")
                if c in ("2", "1.5"):
                    trig = stop["triggered"].get(f"{float(c)}")
                at = trig if trig is not None else stop["steps"]
                sc, ho = E / f"scores/{name}{suffix}_val10k.json", E / f"heldout/{name}{suffix}.json"
                if c != "1" and trig is None:
                    rows.append(dict(model=model, nfe=n, seed=s, c=c, status="never triggered (run capped)", steps=None))
                    continue
                rows.append(dict(model=model, nfe=n, seed=s, c=c, status="converged" if trig is not None else "NOT CONVERGED (cap)", steps=at,
                                 fid10k=json.loads(sc.read_text())["fid"] if sc.exists() else None,
                                 heldout_mmd=json.loads(ho.read_text())["heldout_mmd"] if ho.exists() else None,
                                 train_gpu_s=per_step * at, check_gpu_s=tm.get("check_gpu_seconds"), gpu=tm["gpu"],
                                 ratio_median=st.median(ratios), ratio_first=ratios[0], method_version=d.get("method_version")))
            old = json.loads((M / f"results/experiments/endpoint/controls/{model}_N{n}_s{s}_A1.json").read_text())
            rows.append(dict(model=model, nfe=n, seed=s, c="old wall-clock run", status="budget", steps=old["steps"],
                             fid10k=json.loads((M / f"results/experiments/endpoint/scores/{model}_N{n}_s{s}_A1_val10k.json").read_text())["fid"],
                             heldout_mmd=json.loads((M / f"results/experiments/latent_conventions/relax/base_{model}_N{n}_s{s}_A1_heldout.json").read_text())["heldout_mmd"]
                             if (M / f"results/experiments/latent_conventions/relax/base_{model}_N{n}_s{s}_A1_heldout.json").exists() else None))
keys = ["model", "nfe", "seed", "c", "status", "steps", "fid10k", "heldout_mmd", "train_gpu_s", "check_gpu_s", "ratio_first", "ratio_median", "gpu", "method_version", "precision"]
(E / "tracker").mkdir(exist_ok=True)
with open(E / "tracker/stop_calibration.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        r["precision"] = "previous path" if r["c"].startswith("old") else "bf16 defaults" + (" (since reverted for EDM2)" if r["model"] == "edm2" else "")
        w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
for model in ("sit", "edm2"):
    for n in (4, 6):
        for c in ("2", "1.5", "1", "old wall-clock run"):
            g = [r for r in rows if r["model"] == model and r["nfe"] == n and r["c"] == c and r.get("fid10k") is not None]
            if g:
                print(f"{model} N{n} c={c:>18}: steps {[r['steps'] for r in g]} fid10k {st.mean(r['fid10k'] for r in g):.2f} "
                      f"({min(r['fid10k'] for r in g):.2f}-{max(r['fid10k'] for r in g):.2f}) n={len(g)} status {[r['status'][:4] for r in g]}")
