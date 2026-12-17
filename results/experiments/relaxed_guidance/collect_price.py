"""STEP 1 readout (CPU): prices/*.json -> price_summary.csv (one row per control and scope; tracker dataset g_price) and a
markdown table on stdout. Scopes: total (the whole relaxation, projected off the CFG-consistent directions), step<j> (column
E[:, j]), per_step_scales (the N scale directions), global_scale (one s), own (S2's own coordinates: stationarity).
norm / floor = gradient norm and its C1 sampling floor; price_rel / price_floor_rel = predicted first-order decrease of J for a
1 % RMS trust step, over J; z = dJ/ds / SE (per step and global; < 0 wants more guidance)."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from provenance import stamp  # noqa: E402

O = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler/results/experiments/relaxed_guidance")


def main():
    rows = []
    for f in sorted((O / "prices").glob("*.json")):
        d = json.loads(f.read_text())
        model = "sit" if d["model"].startswith("sit") else d["model"]
        base = dict(model=model, guidance=d["guidance"], nfe=d["nfe"], seed=d["seed"], J=d["J"], method_version=d["method_version"],
                    code_commit=d["code_commit"][:7], source=str(f.relative_to(O.parents[2])))
        def add(scope, norm=None, floor=None, price=None, z=None, ds=None):
            rows.append(dict(base, scope=scope, norm=norm, floor=floor, norm_over_floor=None if norm is None else norm / floor,
                             price_rel=None if price is None else price["price_rel"], price_floor_rel=None if price is None else price["floor_rel"],
                             z=z, trust_ds=ds))
        r = d["relaxation"]
        add("total", r["norm"], r["floor"], r["price"])
        for s in d["per_step"]:
            add(f"step{s['step']}", s["norm"], s["floor"], s["price"], s["z"], d["per_step_scale"]["trust_step_ds"][s["step"]])
        add("per_step_scales", price=d["per_step_scale"]["price"])
        g = d["global_scale"]
        add("global_scale", price=g["price"], z=g["dJ_ds"] / g["dJ_ds_se"])
        add("own", d["own"]["norm"], d["own"]["floor"], d["own"]["price"])
    keys = list(rows[0])
    with open(O / "price_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    (O / "price_summary.json").write_text(json.dumps(stamp(dict(rows=rows, definitions=__doc__, plain_name="relaxed guidance price summary", registry_row="none")), indent=1))
    fmt = lambda v, p=3: "" if v is None else f"{v:.{p}g}"  # noqa: E731
    print("| model | NFE | seed | J | total norm/floor | total price/J (floor) | per-step-scales price/J | global-s price/J (z) | z per step (eval 0..N-1) | own norm/floor |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted({(r["model"], r["nfe"], r["seed"]) for r in rows}):
        sel = {r["scope"]: r for r in rows if (r["model"], r["nfe"], r["seed"]) == key}
        t, g, o, ps = sel["total"], sel["global_scale"], sel["own"], sel["per_step_scales"]
        zs = ", ".join(f"{sel[f'step{j}']['z']:+.1f}" for j in range(key[1]))
        print(f"| {key[0]} | {key[1]} | {key[2]} | {t['J']:.3g} | {fmt(t['norm_over_floor'], 2)} | {t['price_rel']:.3f} ({t['price_floor_rel']:.3f}) | "
              f"{ps['price_rel']:.3f} | {g['price_rel']:.3f} ({g['z']:+.1f}) | {zs} | {fmt(o['norm_over_floor'], 2)} |")


if __name__ == "__main__":
    main()
