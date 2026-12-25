"""I1 readout of Directive I (CPU), rules.md: prices of query placement (and of free row sums) at the recipe_v2 S2 samplers next to the realized Stage 1
gain of S2 + AFS over S2. Writes tracker/query_price.csv and price_verdicts.json. Incomplete models are reported for the cells they have."""
import csv
import json
import statistics as st
from pathlib import Path

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments")
E = M / "query_placement"
bench = {(r["model"], int(r["nfe"])): r for r in csv.DictReader(open(M / "recipe_v2/tracker/budget_v2.csv")) if r["seed"] == "mean" and r["arm"] == "S2 + AFS"}
KEYS = ("J", "dJ_dr", "dJ_dr_se", "dJ_dtau", "dJ_dc", "dJ_dc_se", "price_tau", "price_c", "price_query", "price_rows", "floor_tau", "floor_c", "floor_rows")


def ranks(v):
    return [sorted(v).index(x) for x in v]


def spearman(a, b):
    a, b = ranks(a), ranks(b)
    return st.correlation(a, b) if len(set(a)) > 1 and len(set(b)) > 1 else None


rows, cells = [], {}
for model in ("sit", "edm2"):
    for n in (3, 4, 5, 6):
        p = E / f"prices/{model}_{n}.json"
        if not p.exists():
            continue
        got = json.loads(p.read_text())["rows"]
        assert len(got) == 3
        m = dict(model=model, nfe=n, seed="mean", **{k: st.mean(r[k] for r in got) for k in KEYS})
        # the seeds share their noises, so the SE of the seed mean is not reduced by sqrt(3)
        z = m["dJ_dr"] / m["dJ_dr_se"]
        m.update(z_r=z, z_c=m["dJ_dc"] / m["dJ_dc_se"], sign="+" if z < -2 else "-" if z > 2 else "0", seeds_toward_lower_tau=sum(r["dJ_dr"] < 0 for r in got),
                 fid_gain_afs=float(bench[model, n]["gain_fid50k"]), z_fid_afs=float(bench[model, n]["z_fid50k"]), mmd_gain_afs=float(bench[model, n]["gain_heldout_mmd"]))
        rows += [dict(model=model, nfe=n, seed=r["seed"], **{k: r[k] for k in KEYS}, z_r=r["z_r"], z_c=r["z_c"]) for r in got] + [m]
        cells[model, n] = m
verdict = {}
for model in ("sit", "edm2"):
    c = [cells[model, n] for n in (3, 4, 5, 6) if (model, n) in cells]
    if not c:
        continue
    gains = [r["z_fid_afs"] > 2 for r in c]
    verdict[model] = dict(cells=len(c), sign_accuracy=sum((r["sign"] == "+") == g for r, g in zip(c, gains)) / len(c),
                          raw_sign_accuracy=sum((r["dJ_dr"] < 0) == g for r, g in zip(c, gains)) / len(c),
                          **{f"spearman_{p}_{g}": spearman([r[p] for r in c], [r[g] for r in c]) for p in ("price_tau", "price_query", "price_rows") for g in ("fid_gain_afs", "mmd_gain_afs")},
                          price_query_by_nfe=[r["price_query"] for r in c], price_rows_by_nfe=[r["price_rows"] for r in c], fid_gain_by_nfe=[r["fid_gain_afs"] for r in c])
keys = list(dict.fromkeys(k for r in reversed(rows) for k in r))
with open(E / "tracker/query_price.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys)
    w.writeheader()
    w.writerows({k: f"{v:.4g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
(E / "price_verdicts.json").write_text(json.dumps(verdict, indent=1))
for r in cells.values():
    print(f"{r['model']} N{r['nfe']} J {r['J']:.2e} z_tau {r['z_r']:+.1f} (sign {r['sign']}, {r['seeds_toward_lower_tau']}/3 seeds lower) z_c {r['z_c']:+.1f} | price/J: tau {100*r['price_tau']/r['J']:.1f}% (floor {100*r['floor_tau']/r['J']:.1f}) c {100*r['price_c']/r['J']:.1f}% ({100*r['floor_c']/r['J']:.1f}) query {100*r['price_query']/r['J']:.1f}% rows {100*r['price_rows']/r['J']:.1f}% ({100*r['floor_rows']/r['J']:.1f}) | abs query {r['price_query']:.2e} rows {r['price_rows']:.2e} | AFS FID gain {r['fid_gain_afs']:+.2f} MMD {r['mmd_gain_afs']:.2e}")
print(json.dumps(verdict, indent=1))
