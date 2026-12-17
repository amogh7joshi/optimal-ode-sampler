"""Directive B STEP 2 readout (CPU): prices/<model>_N<n>_s<seed>_<A1|A2>.json -> tracker/latent_prices.csv and, with --predict,
the STEP 2 section of predictions.md (written once; refuses to overwrite).

Base per convention: the free-endpoint S2 point (A1) for every convention but the endpoint, which binds only at the fixed-
endpoint point (A2). Per cell (model, NFE) and cost: price = predicted first-order decrease of the held-out cost for a step of
output RMS 0.01 rms(ref) (prices.py), mean and sd over seeds; price_rel = price / J; noise floor = the price of a gradient
equal to its own quarter SE, diagonal metric: delta sqrt(sum_i (se_i / rms_i)^2), mean over seeds.
Prediction under MMD (fixed before STEP 3): rank = order of mean price (1 = largest); predicted sign "+" (relaxing it alone
lowers FID and the held-out objective) if mean price > 2 x noise floor, else "0" (no change beyond noise).
"""
import csv
import json
import statistics as st
import sys
import time
from pathlib import Path

E = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/latent_conventions")
CELLS = [("sit", 4), ("sit", 6), ("edm2", 4), ("edm2", 6)]
CONV = ("endpoint", "levels", "consistency", "x0_scale", "afs", "history", "own")
SEEDS = (123, 124, 125)


def floor(r: dict, delta: float) -> float:
    return delta * sum((se / rms) ** 2 for se, rms in zip(r["gradient_se"], r["rms_per_coordinate"]) if rms > 0) ** 0.5


def rows():
    out = []
    for model, n in CELLS:
        for cost in ("mmd", "mse", "feat_paired"):
            for c in CONV:
                arm = "A2" if c == "endpoint" else "A1"
                vals = []
                for s in SEEDS:
                    p = E / f"prices/{model}_N{n}_s{s}_{arm}.json"
                    if not p.exists():
                        continue
                    d = json.loads(p.read_text())
                    r = d["costs"][cost]["conventions"].get(c)
                    if r:
                        vals.append((r["price"], r["price_rel"], floor(r, d["trust_delta"]), len(r["coordinates"]), d["costs"][cost]["J"]))
                if not vals:
                    continue
                pr = [v[0] for v in vals]
                out.append(dict(model=model, nfe=n, cost=cost, convention=c, base="S2 fixed endpoint" if arm == "A2" else "S2 free endpoint",
                                n_seeds=len(vals), n_coordinates=vals[0][3], price=st.mean(pr), price_sd=st.stdev(pr) if len(pr) > 1 else "",
                                price_rel=st.mean(v[1] for v in vals), noise_floor=st.mean(v[2] for v in vals), J=st.mean(v[4] for v in vals),
                                seeds=" / ".join(f"{v:.3g}" for v in pr)))
    for model, n in CELLS:
        for cost in ("mmd", "mse", "feat_paired"):
            group = [r for r in out if r["model"] == model and r["nfe"] == n and r["cost"] == cost and r["convention"] not in ("own", "history")]
            for i, r in enumerate(sorted(group, key=lambda r: -r["price"])):
                r["rank"] = i + 1
            for r in out:
                if r["model"] == model and r["nfe"] == n and r["cost"] == cost:
                    r["predicted_sign"] = "+" if r["price"] > 2 * r["noise_floor"] else "0"
    return out


def main():
    rs = rows()
    (E / "tracker").mkdir(exist_ok=True)
    keys = ["model", "nfe", "cost", "convention", "base", "n_seeds", "n_coordinates", "price", "price_sd", "price_rel", "noise_floor",
            "predicted_sign", "rank", "J", "seeds"]
    with open(E / "tracker/latent_prices.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        for r in rs:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(len(rs), "rows")
    if "--predict" in sys.argv:
        pred = E / "predictions.md"
        text = pred.read_text()
        assert "## STEP 2 predictions" not in text, "STEP 2 predictions already written"
        lines = ["", "## STEP 2 predictions (MMD; written " + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + ", before any STEP 3 run)",
                 "Rank 1 = largest predicted first-order decrease of the held-out MMD (prices.py, tracker latent_prices). Sign '+': relaxing",
                 "the convention alone lowers FID-10k and the held-out MMD; '0': no change beyond noise. History is not binding at the",
                 "free-endpoint S2 point (S2 frees it): reported as a stationarity check, not relaxed in STEP 3.", ""]
        for model, n in CELLS:
            g = sorted([r for r in rs if r["model"] == model and r["nfe"] == n and r["cost"] == "mmd" and "rank" in r], key=lambda r: r["rank"])
            lines.append(f"- {model} NFE {n}: " + "; ".join(f"{r['rank']}. {r['convention']} {r['predicted_sign']} (price {r['price']:.3g}, floor {r['noise_floor']:.2g})" for r in g))
        pred.write_text(text + "\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
