"""Tracker files of the Main results tab under recipe_v2 (CPU). Writes recipe_v2/tracker/
  main_benchmark_v2.csv  docs/tracker/main_benchmark.csv with our latent-model rows replaced by recipe_v2: "ours" = S2, "ours_afs" = S2 + AFS; the former rows
                         are kept as "ours_recipe_v1"; missing baseline FD-DINOv2 cells filled from Directive G. Pixel models unchanged.
  main_metrics.csv       every metric of ours, the baselines (Directive G on Ionic; NFE 4 from metrics_v2), the reference solvers and real images."""
import csv
import json
import re
from pathlib import Path

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
X = M / "results/experiments"
OUT = X / "recipe_v2/tracker"
LATENT = ("sit", "flowdcn", "edm2")
METRICS = dict(fid="fid50k", inception_score="inception_score", clip_top1="clip_top1", clip_top5="clip_top5", precision="precision", recall="recall", fd_dinov2="fd_dinov2")

old = list(csv.DictReader(open(M / "docs/tracker/main_benchmark.csv")))
ours = {}
for name in ("final_bench", "budget_v2"):
    for r in csv.DictReader(open(OUT / f"{name}.csv")):
        if r["seed"] == "mean" and r["arm"] in ("S2", "S2 + AFS"):
            ours[r["model"], r["nfe"], "ours" if r["arm"] == "S2" else "ours_afs"] = r
G = {(p[0], p[2], p[1]): json.loads(f.read_text()) for f in (X / "directive_g/scores").glob("*50k.json") for p in [re.match(r"(\w+?)_(\d)steps_(\w+)_bank0", f.name).groups()]}

bench, field = [], dict(fid50k="fid50k", fd_dinov2_50k="fd_dinov2")
fills = 0
have = {(r["model_key"], r["method_key"], r["nfe"], r["metric"]) for r in old}
for r in old:
    if r["model_key"] in LATENT and r["method_key"] == "ours":
        for key, label in (("ours", "Ours (S2)"), ("ours_afs", "Ours + analytical first step")):
            v = ours.get((r["model_key"], r["nfe"], key))
            if v is None and key == "ours_afs":
                continue
            row = dict(r, method_key=key, method_label=label, method_group="ours")
            if v:
                k = field[r["metric"]]
                row.update(value=v[k], sd=v[k + "_sd"], n_seeds="3", status="done", source="results/experiments/recipe_v2 (tracker/final_bench; budget_v2)", note="recipe_v2")
            else:
                row.update(value="", sd="", n_seeds="", status="not_run", source="", note="not part of the recipe_v2 runs")
            bench.append(row)
        if r["status"] == "done":
            bench.append(dict(r, method_key="ours_recipe_v1", method_label="Ours, earlier training recipe", method_group="ours_older", note="recipe_v1; " + r["note"]))
        continue
    g = G.get((r["model_key"], r["method_key"], r["nfe"]))
    if g and r["status"] == "done":
        want = g[dict(fid50k="fid", fd_dinov2_50k="fd_dinov2")[r["metric"]]]
        assert abs(float(r["value"]) - want) < max(0.05, 0.003 * want), r
    bench.append(r)
for (m, a, n), g in G.items():
    if (m, a, n, "fd_dinov2_50k") not in have:
        base = next(r for r in old if (r["model_key"], r["method_key"], r["nfe"], r["metric"]) == (m, a, n, "fid50k"))
        bench.append(dict(base, metric="fd_dinov2_50k", value=f"{g['fd_dinov2']:.3f}", sd="", source="results/experiments/directive_g/scores", note="Directive G; Ionic"))
        fills += 1
with open(OUT / "main_benchmark_v2.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(old[0]))
    w.writeheader()
    w.writerows(bench)

labels = {(r["model_key"], r["method_key"]): (r["method_label"], r["method_group"]) for r in old}
rows = []


def add(model, nfe, method, kind, d, repeats):
    rows.append(dict(model=model, nfe=nfe, method=method.replace(",", ";"), kind=kind, repeats=repeats, **{v: f"{float(d[k]):.5g}" if d.get(k) not in (None, "") else "" for k, v in METRICS.items()}))


for (m, n, key), r in ours.items():
    add(m, n, "Ours (S2)" if key == "ours" else "Ours + analytical first step", "ours", dict(r, fid=r["fid50k"]), "3 trained samplers")
for (m, a, n), g in G.items():
    add(m, n, *labels[m, a], g, "1")
alias = {("edm2", "gs"): "gs_full", ("edm2", "gas"): "gas_full", ("edm2", "ld3"): "ld3_full", ("edm2", "amed"): "amed_full", ("sit", "dss"): "dss_retrained", ("flowdcn", "dss"): "dss_retrained"}
for f in sorted((X / "metrics_v2/scores").glob("*.json")):
    m, a = f.stem.split("_", 1)
    if m in LATENT and not a.startswith("ours") and a != "reference":
        key = alias.get((m, a), a)
        if (m, key, "4") not in G:
            add(m, "4", *labels[m, key], json.loads(f.read_text()), "1")
ref = X / "reference_ceilings/scores"
for m, f, label in (("sit", X / "metrics_v2/scores/sit_reference.json", "Reference solver (Euler, 250 calls)"), ("flowdcn", ref / "flowdcn_reference.json", "Reference solver (Euler, 250 calls)"),
                    ("edm2", ref / "edm2_reference.json", "Reference solver (Heun, 127 calls)")):
    add(m, "", label, "ceiling", json.loads(f.read_text()), "1")
for m, s in (("sit", 256), ("flowdcn", 256), ("edm2", 512)):
    add(m, "", "Real validation images", "ceiling", json.loads((X / f"metrics_v2/scores/imagenet{s}_validation.json").read_text()), "1")
order = dict(ours=0, learned_baseline=1, training_free=2, ceiling=3)
rows.sort(key=lambda r: (LATENT.index(r["model"]), r["nfe"] or "9", order[r["kind"]], float(r["fid50k"])))
assert len({(r["model"], r["nfe"], r["method"]) for r in rows}) == len(rows)
with open(OUT / "main_metrics.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print("bench rows", len(bench), "filled", fills, "| metrics rows", len(rows), "with all metrics", sum(all(r[k] for k in METRICS.values()) for r in rows))
for m in LATENT:
    for n in "34568":
        base = [r for r in bench if (r["model_key"], r["nfe"], r["metric"], r["status"]) == (m, n, "fid50k", "done") and not r["method_group"].startswith("ours")]
        o = ours.get((m, n, "ours"))
        if o and base:
            b = min(base, key=lambda r: float(r["value"]))
            a = ours.get((m, n, "ours_afs"))
            print(m, n, "S2", o["fid50k"], "AFS", a and a["fid50k"], "| best baseline", b["method_label"], b["value"])
