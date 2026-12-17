"""Directive B STEP 3 readout (CPU): each convention relaxed alone (MMD) vs its base, against the STEP 2 MMD prices.

Gain per seed (seed-matched; positive = the relaxation helps): dFID = FID-10k(base) - FID-10k(relaxed) (val noise, 10k);
dObj = held-out MMD(base) - held-out MMD(relaxed) (heldout.py, test[:1000], same script for both). Base: the free-endpoint S2
run (endpoint study A1) for levels / consistency / x0_scale / afs; for the endpoint the fixed-endpoint run (A2) with relaxed = A1.
Per cell (model, NFE), over the 5 conventions: Spearman of the mean MMD price (tracker/latent_prices.csv) with mean dFID and
with mean dObj; sign accuracy against predictions.md (sign '+': gain > 2 SE, SE = sd of the 3 paired differences / sqrt 3;
'0': |gain| <= 2 SE), for dFID and dObj; whether the largest-price convention has the largest mean gain.
Writes relax/relax.json and tracker/latent_relax.csv."""
import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from provenance import stamp  # noqa: E402

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
E = M / "results/experiments/latent_conventions"
ES = M / "results/experiments/endpoint/scores"
CELLS = [("sit", 4), ("sit", 6), ("edm2", 4), ("edm2", 6)]
CONV = ("endpoint", "levels", "consistency", "x0_scale", "afs")
SEEDS = (123, 124, 125)


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(order):
            r[i] = k + 1.0
        return r
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return num / (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def main():
    prices = {(r["model"], int(r["nfe"]), r["convention"]): r for r in csv.DictReader(open(E / "tracker/latent_prices.csv")) if r["cost"] == "mmd"}
    rows, cells = [], []
    for model, n in CELLS:
        per = {}
        for c in CONV:
            gains = []
            for s in SEEDS:
                if c == "endpoint":
                    b_fid, r_fid = (load(ES / f"{model}_N{n}_s{s}_{a}_val10k.json") for a in ("A2", "A1"))
                    b_obj, r_obj = (load(E / f"relax/base_{model}_N{n}_s{s}_{a}_heldout.json") for a in ("A2", "A1"))
                else:
                    name = f"{model}_{n}steps_mmd_s2_relax{c.replace('_', '')}_seed{s}"
                    b_fid, r_fid = load(ES / f"{model}_N{n}_s{s}_A1_val10k.json"), load(E / f"scores/{name}_val10k.json")
                    b_obj, r_obj = load(E / f"relax/base_{model}_N{n}_s{s}_A1_heldout.json"), load(E / f"relax/{name}_heldout.json")
                if None in (b_fid, r_fid, b_obj, r_obj):
                    continue
                g = dict(model=model, nfe=n, convention=c, seed=s, fid10k_base=b_fid["fid"], fid10k_relaxed=r_fid["fid"],
                         dFID=b_fid["fid"] - r_fid["fid"], mmd_base=b_obj["heldout_mmd"], mmd_relaxed=r_obj["heldout_mmd"],
                         dObj=b_obj["heldout_mmd"] - r_obj["heldout_mmd"])
                gains.append(g)
                rows.append(g)
            if not gains:
                continue
            p = prices[(model, n, c)]
            m = dict(model=model, nfe=n, convention=c, seed="mean", n_seeds=len(gains), price=float(p["price"]), predicted_sign=p["predicted_sign"],
                     rank_price=int(p["rank"]))
            for k in ("dFID", "dObj", "fid10k_base", "fid10k_relaxed", "mmd_base", "mmd_relaxed"):
                v = [g[k] for g in gains]
                m[k], m[k + "_sd"] = st.mean(v), st.stdev(v) if len(v) > 1 else 0.0
            for k in ("dFID", "dObj"):
                se = m[k + "_sd"] / len(gains) ** 0.5
                m[k + "_se"] = se
                m[k + "_sign"] = ("+" if m[k] > 2 * se else "-" if m[k] < -2 * se else "0") if len(gains) >= 2 else "n/a (1 seed)"
                m[k + "_sign_correct"] = m[k + "_sign"] == m["predicted_sign"] if len(gains) >= 2 else None
            per[c] = m
            rows.append(m)
        if len(per) < 3:
            continue
        conv = list(per)
        pr = [per[c]["price"] for c in conv]
        cell = dict(model=model, nfe=n, conventions=conv,
                    spearman_price_dFID=spearman(pr, [per[c]["dFID"] for c in conv]), spearman_price_dObj=spearman(pr, [per[c]["dObj"] for c in conv]),
                    sign_accuracy_dFID=st.mean(per[c]["dFID_sign_correct"] for c in conv if per[c]["dFID_sign_correct"] is not None),
                    sign_accuracy_dObj=st.mean(per[c]["dObj_sign_correct"] for c in conv if per[c]["dObj_sign_correct"] is not None),
                    incomplete=[f"{c} ({per[c]['n_seeds']} seeds)" for c in conv if per[c]["n_seeds"] < 3],
                    largest_price=max(conv, key=lambda c: per[c]["price"]), largest_dFID=max(conv, key=lambda c: per[c]["dFID"]),
                    largest_dObj=max(conv, key=lambda c: per[c]["dObj"]))
        relaxed_only = [c for c in conv if c != "endpoint"]
        cell.update(largest_price_new_runs=max(relaxed_only, key=lambda c: per[c]["price"]), largest_dFID_new_runs=max(relaxed_only, key=lambda c: per[c]["dFID"]))
        cell["largest_price_gives_largest_dFID"] = cell["largest_price"] == cell["largest_dFID"]
        cell["largest_price_gives_largest_dObj"] = cell["largest_price"] == cell["largest_dObj"]
        cells.append(cell)
        rows.append(dict(model=model, nfe=n, convention="cell summary", seed="", spearman_price_dFID=cell["spearman_price_dFID"],
                         spearman_price_dObj=cell["spearman_price_dObj"], sign_accuracy_dFID=cell["sign_accuracy_dFID"],
                         sign_accuracy_dObj=cell["sign_accuracy_dObj"], largest=f"price {cell['largest_price']}, dFID {cell['largest_dFID']}, dObj {cell['largest_dObj']}"))
    (E / "relax/relax.json").write_text(json.dumps(stamp(dict(cells=cells, rows=rows, definitions=__doc__, plain_name="single relaxations vs prices",
                                                             registry_row="none")), indent=1))
    keys = ["model", "nfe", "convention", "seed", "n_seeds", "price", "rank_price", "predicted_sign", "fid10k_base", "fid10k_relaxed", "dFID", "dFID_sd",
            "dFID_sign", "mmd_base", "mmd_relaxed", "dObj", "dObj_sd", "dObj_sign", "spearman_price_dFID", "spearman_price_dObj", "sign_accuracy_dFID",
            "sign_accuracy_dObj", "largest"]
    with open(E / "tracker/latent_relax.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    for c in cells:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()}))


if __name__ == "__main__":
    main()
