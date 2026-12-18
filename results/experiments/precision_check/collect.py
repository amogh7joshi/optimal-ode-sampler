"""Readout of the NFE 6 seed-123 precision checks (EDM2: decision_rule.md; SiT: decision_rule_sit.md): FID-10k and held-out MMD per path, repeat and step, all
scored on the old path; mean, sd, range, difference and 2-SE test per step; the two original controls re-scored; training GPU time."""
import csv
import json
import statistics as st
import sys
from pathlib import Path

MODEL = sys.argv[1] if len(sys.argv) > 1 else "edm2"  # edm2 or sit (both NFE 6, seed 123)

E = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/precision_check")
rows, g = [], {}
read = lambda n: (json.loads((E / f"scores/{n}_val10k.json").read_text())["fid"], json.loads((E / f"heldout/{n}.json").read_text())["heldout_mmd"])  # noqa: E731
for n, label in (("original_old_403", "original, old path, 403 steps"), ("original_calibration_600", "original, bf16 path, 600 steps")):
    if MODEL == "edm2" and (E / f"heldout/{n}.json").exists():
        f, h = read(n)
        rows.append(dict(path=label, fid10k=f, heldout_mmd=h))
for step in (403, 600, 1500):
    for path in ("old", "new"):
        for r in (1, 2, 3):
            base = f"{MODEL}_6steps_mmd_s2_freeendpoint_seed123_{path}path_repeat{r}"
            if not (E / f"heldout/{base}_step{step}.json").exists():
                continue
            f, h = read(f"{base}_step{step}")
            t = json.loads((E / f"controls/{base}.json").read_text())["timing"]["train_gpu_seconds"]
            rows.append(dict(step=step, path=path, repeat=r, fid10k=f, heldout_mmd=h, train_gpu_s_1500=t))
            g.setdefault((step, path), []).append((f, h))
    if step == 1500 and MODEL == "edm2":  # a 4th old-path repeat: the 2d run of the same cell (same EDM2 code path, bit-equal start cost)
        C, n = E.parent / "converged_reruns", "edm2_6steps_mmd_s2_freeendpoint_seed123"
        f, h = json.loads((C / f"scores/{n}_val10k.json").read_text())["fid"], json.loads((C / f"heldout/{n}.json").read_text())["heldout_mmd"]
        rows.append(dict(step=step, path="old", repeat="4 (2d run)", fid10k=f, heldout_mmd=h,
                         train_gpu_s_1500=json.loads((C / f"controls/{n}.json").read_text())["timing"]["train_gpu_seconds"]))
        g[(step, "old")].append((f, h))
    if all(len(g.get((step, p), [])) > 1 for p in ("old", "new")):
        for i, k in enumerate(("fid10k", "heldout_mmd")):
            o, n = ([v[i] for v in g[(step, p)]] for p in ("old", "new"))
            se = (st.variance(o) / len(o) + st.variance(n) / len(n)) ** 0.5
            d = st.mean(n) - st.mean(o)
            print(f"step {step} {k}: old {st.mean(o):.4g} sd {st.stdev(o):.2g} ({min(o):.4g}-{max(o):.4g}) | new {st.mean(n):.4g} sd {st.stdev(n):.2g} "
                  f"({min(n):.4g}-{max(n):.4g}) | new-old {d:+.3g} = {d / se:+.1f} SE")
for r in rows:
    print({k: (round(v, 8) if isinstance(v, float) else v) for k, v in r.items()})
(E / "tracker").mkdir(exist_ok=True)
with open(E / f"tracker/precision_check_{MODEL}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["step", "path", "repeat", "fid10k", "heldout_mmd", "train_gpu_s_1500"])
    w.writeheader(); w.writerows(rows)
