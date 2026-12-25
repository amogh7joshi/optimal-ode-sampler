"""I0 readout: query_check.csv (per checkpoint and 3-seed mean per cell) from query_check_*.json, and guidance_check.csv from the guidance check scores."""
import csv
import json
import statistics as st
from pathlib import Path

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments")
KEYS = ("tau", "c", "rel_rms_exact", "rel_rms_family", "rel_rms_slack_only", "mmd_s2", "mmd_afs", "mmd_family", "mmd_slack_only", "slack_first", "slack_max_abs")


def write(path, rows):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({k: f"{v:.4g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


raw = [r for f in sorted((M / "query_placement").glob("query_check_*.json")) for r in json.loads(f.read_text())["rows"]]
assert len(raw) == 24 and all(r["tau_in_range"] and r.get("off_equals_s2", True) for r in raw)
rows = []
for model in ("sit", "edm2"):
    for n in (3, 4, 5, 6):
        got = [dict(r, slack_first=r["slack"][0], slack_max_abs=max(map(abs, r["slack"]))) for r in raw if (r["model"], r["nfe"]) == (model, n)]
        rows += [dict(model=model, nfe=n, seed=r["seed"], **{k: r[k] for k in KEYS}) for r in got]
        rows.append(dict(model=model, nfe=n, seed="mean", **{k: st.mean(r[k] for r in got) for k in KEYS}))
write(M / "query_placement/tracker/query_check.csv", rows)
for r in rows:
    if r["seed"] == "mean":
        gain = r["mmd_s2"] - r["mmd_afs"]
        print(r["model"], r["nfe"], {k: float(f"{r[k]:.3g}") for k in KEYS}, "share of gain kept: placement only %.0f%%, slack only %.0f%%" % (100 * (r["mmd_s2"] - r["mmd_family"]) / gain, 100 * (r["mmd_s2"] - r["mmd_slack_only"]) / gain))
out = []
for solver, gs in (("S2", ("1.25", "1.375", "1.5", "1.65", "1.8", "2.0", "2.2")), ("S4", ("1.375",))):
    for g in gs:
        d = [json.loads((M / f"guidance_check/scores/sit_4steps_{solver.lower()}_seed{s}_at{g}_10k.json").read_text()) for s in (123, 124, 125)]
        row = dict(solver=solver, guidance=g)
        for k, name in (("fid", "fid10k"), ("precision",) * 2, ("recall",) * 2, ("inception_score",) * 2, ("clip_top1",) * 2, ("fd_dinov2",) * 2):
            row.update({name: st.mean(x[k] for x in d), name + "_sd": st.stdev(x[k] for x in d)})
        out.append(row)
write(M / "guidance_check/tracker/guidance_check.csv", out)
