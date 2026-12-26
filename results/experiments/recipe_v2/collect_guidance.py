"""Guidance check readout (exploratory; SiT NFE 4, 10k samples): each arm at guidance 1.375 against S2's guidance curve at the guidance where S2 has the arm's
recall (rule in guidance_check/README.md). Writes guidance_check/readout_<arm>.json and tracker/guidance_check.csv."""
import csv
import json
import statistics as st
from pathlib import Path

G = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/guidance_check")
SEEDS, GS = (123, 124, 125), ("1.25", "1.375", "1.5", "1.65", "1.8", "2.0", "2.2", "2.5", "3.0", "3.5")
K = dict(fid="fid10k", precision="precision", recall="recall", inception_score="inception_score", clip_top1="clip_top1", fd_dinov2="fd_dinov2")
load = lambda arm, g: {k: [json.loads((G / f"scores/sit_4steps_{arm}_seed{s}_at{g}_10k.json").read_text())[k] for s in SEEDS] for k in K}  # noqa: E731
curve, rows = {g: load("s2", g) for g in GS}, []
mean = lambda d, k: st.mean(d[k])  # noqa: E731
for arm, label in (("s4", "S4"), ("relaxedguidance", "relaxed guidance")):
    x = load(arm, "1.375")
    i = next((i for i in range(1, len(GS)) if mean(curve[GS[i]], "recall") <= mean(x, "recall")), None)
    reached = i is not None
    if not reached:  # the rule: S2 never has the arm's recall, so compare at S2's lowest recall
        i, w = min(range(1, len(GS)), key=lambda j: mean(curve[GS[j]], "recall")), 1.0
    else:
        a, b = (mean(curve[GS[j]], "recall") for j in (i - 1, i))
        w = (a - mean(x, "recall")) / (a - b)
    out = dict(arm=label, matched_guidance=(1 - w) * float(GS[i - 1]) + w * float(GS[i]), recall_reached=reached,
               s2_best_fid=min((mean(curve[g], "fid"), g) for g in GS))
    for k in K:
        m = [(1 - w) * p + w * q for p, q in zip(curve[GS[i - 1]][k], curve[GS[i]][k])]
        d = st.mean(x[k]) - st.mean(m)
        out[k] = dict(arm=st.mean(x[k]), s2_matched=st.mean(m), diff=d, z=d / ((st.variance(x[k]) + st.variance(m)) / 3) ** 0.5)
    (G / f"readout_{arm}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
for label, g, d in [("S2", g, curve[g]) for g in GS] + [("S4", "1.375", load("s4", "1.375")), ("relaxed guidance", "1.375", load("relaxedguidance", "1.375"))]:
    r = dict(solver=label, guidance=g)
    for k, name in K.items():
        r.update({name: f"{st.mean(d[k]):.4g}", name + "_sd": f"{st.stdev(d[k]):.2g}"})
    rows.append(r)
    print(r["solver"], g, r["fid10k"], r["precision"], r["recall"], r["inception_score"], r["clip_top1"], r["fd_dinov2"])
with open(G / "tracker/guidance_check.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
