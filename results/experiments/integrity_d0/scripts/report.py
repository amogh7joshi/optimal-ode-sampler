"""Part 3: reconcile tracker values with raw files, build the (model, NFE) comparison table and the 2-SE flags.
Run (cwd = repo root): python -I /tmp/integrity_d0/scripts/report.py [OUTDIR]  -> OUTDIR/part3_consistency.csv, part3_pairs.csv, part3_recon.txt
"""
import csv
import itertools
import json
import math
import sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/integrity_d0")
D = json.load(open(OUT / "part3_entries.json"))
ent = D["entries"]
T = Path("docs/tracker")

# ---------- reconcile with tracker values ----------
rec = []


def chk(name, tracker_val, mine, tol=6e-4):
    ok = (tracker_val is None and mine is None) or (tracker_val is not None and mine is not None and abs(tracker_val - mine) <= tol)
    rec.append(f"{'OK ' if ok else 'DIFF'} {name}: tracker={tracker_val} raw={mine}")


def f(x):
    try:
        return float(x)
    except Exception:
        return None


by_row = {(e["tracker"], e["row"]): e for e in ent}
for r in csv.DictReader(open(T / "main_benchmark.csv")):
    if r["method_key"] in ("ours", "ours_s1") and r["metric"] == "fid50k" and r["status"] == "done":
        e = by_row.get(("main_benchmark.csv", f"{r['model_key']}|{r['method_key']}|{r['nfe']}|fid50k"))
        if e is None:
            rec.append(f"MISSING raw entry for main {r['model_key']} {r['method_key']} N{r['nfe']}")
            continue
        chk(f"main {r['model_key']} {r['method_key']} N{r['nfe']} mean", f(r["value"]), round(e["mean"], 3))
        sdv = f(r["sd"])
        if sdv is not None:
            chk(f"main {r['model_key']} {r['method_key']} N{r['nfe']} sd", sdv, round(e["sd"], 3) if e["sd"] is not None else None, 1.1e-3)
        if str(e["n_seeds"]) != r["n_seeds"]:
            rec.append(f"DIFF n_seeds main {r['model_key']} {r['method_key']} N{r['nfe']}: tracker={r['n_seeds']} raw={e['n_seeds']}")
for r in csv.DictReader(open(T / "endpoint_summary.csv")):
    for col, ep, tag in (("fid10k_free", "free", "10"), ("fid10k_fixed", "fixed", "10"), ("fid50k_free", "free", "50"), ("fid50k_fixed", "fixed", "50")):
        v = f(r[col])
        if v is None:
            continue
        e = by_row.get(("endpoint_summary.csv", f"{r['model']}|{r['nfe']} (fid{tag}k_{ep})" + ("[step-matched 600]" if int(r["nfe"]) >= 16 else "")))
        chk(f"endpoint {r['model']} N{r['nfe']} {col}", v, round(e["mean"], 3) if e else None)
for r in csv.DictReader(open(T / "cfg_summary.csv")):
    if r["space"] == "S2" and r["objective"] in ("mmd", "mse") and r["cfg"] == r["eval_cfg"]:
        e = by_row.get(("cfg_summary.csv", f"{r['cfg']}|{r['nfe']}|{r['objective']}|{r['endpoint']}|eval{r['cfg']}"))
        chk(f"cfg g{r['cfg']} N{r['nfe']} {r['objective']} {r['endpoint']}", f(r["fid"]), round(e["mean"], 4) if e else None, 6e-4)
for r in csv.DictReader(open("results/experiments/cost_feature_ablation/tracker_summary.csv")):
    if r["part"] in ("A", "B") and r["model"] in ("sit", "edm2"):
        e = by_row.get(("cost_feature_ablation/tracker_summary.csv", f"{r['model']}|{r['part']}|{r['cost']}|{r['features']}|{r['target']}|{r['endpoint']}|{r['nfe']}"))
        if e is None:
            # tracker_summary 'cost' is e.g. A1; raw is 'A1 mmd'
            e = next((x for k, x in by_row.items() if k[0].startswith("cost_feature") and k[1].startswith(f"{r['model']}|{r['part']}|{r['cost']}") and k[1].endswith(f"|{r['features']}|{r['target']}|{r['endpoint']}|{r['nfe']}")), None)
        chk(f"costfeat {r['key']}", f(r["fid"]), round(e["mean"], 4) if e else None, 2e-3)
for r in csv.DictReader(open("results/experiments/pixel_gap/tracker_summary.csv")):
    if r["status"] == "done" and not r["arm"].startswith("ref_") and r["fid_mean"]:
        e = by_row.get(("pixel_gap/tracker_summary.csv", f"{r['dataset']}|{r['nfe']}|{r['arm']}"))
        if e:
            chk(f"pixel_gap {r['key']}", f(r["fid_mean"]), round(e["mean"], 3))
(OUT / "part3_recon.txt").write_text("\n".join(rec) + "\n")
print("reconcile:", sum(x.startswith("OK") for x in rec), "ok;", [x for x in rec if not x.startswith("OK")])

# ---------- comparison table ----------
PROTO = {
    "sit50": "50k | eval noise randn(50000,4,32,32) seed 20, label i%1000 (=make_pairs(20,50000,balanced)) | ADM evaluator, imagenet256 fid.npz (=VIRTUAL_imagenet256_labeled; ADM ref: yes)",
    "sit10": "10k | val noise seed 9000000 (make_pairs(9000000,10000,balanced)) | ADM evaluator, same ref",
    "edm50": "50k | eval noise per-seed 0-49999 | EDM2 Inception stats vs imagenet512 fid.npz (EDM2 ref, not ADM)",
    "edm10": "10k | val noise per-seed 9000000-9009999 | same ref as edm50",
    "pix50": "50k | eval noise per-seed 0-49999 | EDM Inception stats vs dataset fid.npz (not ADM)",
}
cols = ["model", "nfe", "tracker_dataset", "tracker_row", "arm", "n_seeds", "fid_mean", "fid_sd", "seed_fids", "code_version", "code_family", "cfg_guidance", "endpoint", "sigma_N_mean(min-max)", "cost_objective",
        "budget_steps", "fid_n", "eval_noise", "reference_stats", "score_files", "control_files"]
rows = []
for e in ent:
    pk = PROTO[e["protocol_key"]].split(" | ")
    rows.append(dict(model=e["model"], nfe=e["nfe"], tracker_dataset=e["tracker"], tracker_row=e["row"], arm=e["arm"], n_seeds=e["n_seeds"], fid_mean=f"{e['mean']:.4f}",
                     fid_sd="" if e["sd"] is None else f"{e['sd']:.4f}", seed_fids=" / ".join(f"s{s['seed']}:{s['fid']:.3f}" for s in e["seeds"]), code_version=e["code"], code_family=e["family"], cfg_guidance=e["cfg"],
                     endpoint=e["endpoint"], **{"sigma_N_mean(min-max)": "" if e["sigma_N_mean"] is None else f"{e['sigma_N_mean']:.3g} ({e['sigma_N_min']:.3g}-{e['sigma_N_max']:.3g})"},
                     cost_objective=e["cost"], budget_steps=f"{e['budget']}; steps/iters={e['steps']}", fid_n=pk[0], eval_noise=pk[1], reference_stats=pk[2],
                     score_files="; ".join(s["score"] for s in e["seeds"]), control_files="; ".join(s["control"] for s in e["seeds"])))
rows.sort(key=lambda r: (r["model"], int(r["nfe"]), r["tracker_dataset"], r["tracker_row"]))
with open(OUT / "part3_consistency.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

# ---------- pair flags ----------
def se_pair(a, b):
    """(diff, se, note). SE from per-seed sd with n seeds each; single-seed -> use the other's SE only; both single -> None."""
    va = (a["sd"] ** 2 / a["n_seeds"]) if a["sd"] is not None else None
    vb = (b["sd"] ** 2 / b["n_seeds"]) if b["sd"] is not None else None
    if va is not None and vb is not None:
        return a["mean"] - b["mean"], math.sqrt(va + vb), "both multi-seed"
    if va is not None:
        return a["mean"] - b["mean"], math.sqrt(va), f"{b['row']} single-seed: SE from the other only"
    if vb is not None:
        return a["mean"] - b["mean"], math.sqrt(vb), f"{a['row']} single-seed: SE from the other only"
    return a["mean"] - b["mean"], None, "both single-seed: no SE"


def canon_cost(c):
    c = c.lower()
    if "patch" in c or "dinocost" in c or "dinov2" in c:
        return "patch"
    if "cls" in c or c.strip() == "mmd":
        return "cls"
    return c


def attrs(e):
    return dict(cfg=e["cfg"].split(" ")[0], train_cfg=e.get("train_cfg", e["cfg"]).split(" ")[0], space="S1" if "ours_s1" in e["arm"] else "S2/A4no2", endpoint=e["endpoint"].split(" ")[0], n_eval=e["n_eval"], proto=e["protocol_key"],
                family="hist" if "historical" in e["family"] else "src", cost=canon_cost(e["cost"]), objective=e.get("objective", "mmd"),
                budget="steps" if "steps" in e["budget"] and "wall" not in e["budget"] else "wall")


def classify(a, b):
    A, B = attrs(a), attrs(b)
    hard = [f"{lab}: {A[k]} vs {B[k]}" for k, lab in (("cfg", "sampling CFG"), ("train_cfg", "training CFG"), ("space", "control space"), ("endpoint", "endpoint"), ("n_eval", "10k vs 50k"), ("proto", "noise set/ref"), ("objective", "objective"), ("cost", "feature/cost")) if A[k] != B[k]]
    soft = []
    if A["family"] != B["family"]:
        soft.append(f"code family: {a['family']} vs {b['family']}")
    if a["budget"] != b["budget"]:
        soft.append(f"training budget: {a['budget']} vs {b['budget']}")
    return hard, soft


def nominal_ours(e):
    t = e["tracker"]
    if e.get("reused"):
        return False
    if t == "main_benchmark.csv" or t.startswith("final_ours selection"):
        return True
    if t == "endpoint_summary.csv":
        return "[" not in e["row"]
    if t == "cfg_summary.csv":
        return e.get("objective", "mmd") == "mmd"
    if t.startswith("cost_feature"):
        return False  # only reuse rows are "ours"; other arms change cost/features/target
    if t == "pixel_gap/tracker_summary.csv":
        return e["arm"].startswith("pixel_gap base")
    return False


pairs = []
by_key = {}
for e in ent:
    if nominal_ours(e):
        by_key.setdefault((e["model"], e["nfe"]), []).append(e)
for key, es in sorted(by_key.items()):
    # drop exact duplicates: a reused row points at the same control files as another row
    for a, b in itertools.combinations(es, 2):
        ca = {s["control"] for s in a["seeds"]}
        cb = {s["control"] for s in b["seeds"]}
        same_files = ca == cb
        # a cost_feature reuse row is the same numbers as its source row -> record as duplicate, not as an independent pair
        diff, se, note = se_pair(a, b)
        hard, soft = classify(a, b)
        z = None if (se is None or se == 0) else diff / se
        pairs.append(dict(model=key[0], nfe=key[1], a=f"{a['tracker']} :: {a['row']}", b=f"{b['tracker']} :: {b['row']}", a_mean=a["mean"], a_sd=a["sd"], a_n=a["n_seeds"], b_mean=b["mean"], b_sd=b["sd"], b_n=b["n_seeds"],
                          diff=diff, se=se, z=z, note=note, hard_protocol_diffs="; ".join(hard), soft_diffs="; ".join(soft), same_control_files=same_files))
with open(OUT / "part3_pairs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(pairs[0]))
    w.writeheader()
    w.writerows(pairs)
print(len(pairs), "pairs")
fl = [p for p in pairs if p["z"] is not None and abs(p["z"]) > 2]
print("exceed 2SE:", len(fl))
for p in fl:
    print(f"{p['model']} N{p['nfe']}: {p['a']} {p['a_mean']:.3f}(n{p['a_n']}) vs {p['b']} {p['b_mean']:.3f}(n{p['b_n']}) diff {p['diff']:+.3f} se {p['se']:.3f} z {p['z']:+.1f} | hard: {p['hard_protocol_diffs'] or '-'} | soft: {p['soft_diffs'] or '-'}")
