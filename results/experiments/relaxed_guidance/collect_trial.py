"""STEP 2 readout (CPU): trial_summary.csv (one row per run; tracker dataset g_trial), trial_gate.json and markdown on stdout.
Arms per (NFE, seed), SiT CFG 1.375: s2 (matched S2 control; FID-10k = STEP 0's fid10k_s2, same sampler and val noise),
relaxed (warm start, relaxed guidance), continued (warm start, S2 only, same extra budget; not in the gate).
fid10k: val noise (seeds 9000000+), no FD-DINOv2. heldout_mmd: test[:1000]. Gate (predictions.md): per NFE d = mean FID(s2) -
mean FID(relaxed), SE = sqrt(sd_s2^2/3 + sd_relaxed^2/3); pass iff d > 2 SE at NFE 4 and 6 and mean held-out MMD(relaxed) <=
mean held-out MMD(s2) at both. Reference only: our S2 trained and evaluated at CFG 2.0 (tracker cfg dataset, FID-50k)."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from provenance import stamp  # noqa: E402

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
O = M / "results/experiments/relaxed_guidance"
SEEDS = (123, 124, 125)


def load(p):
    return json.loads(Path(p).read_text())


def main():
    rows, price = [], {(r["nfe"], r["seed"], r["scope"]): r for r in csv.DictReader(open(O / "price_summary.csv")) if r["model"] == "sit"}
    for n in (4, 6):
        for s in SEEDS:
            s2 = load(O / f"step0/sit_{n}steps_mmd_s2_freeendpoint_relaxedguidanceinit_seed{s}.json")
            arms = dict(s2=(s2["fid10k_s2"], O / f"scores/sit_{n}steps_mmd_s2_freeendpoint_seed{s}_heldout.json", None))
            for arm, tag in (("relaxed", "relaxedguidance"), ("continued", "continued")):
                name = f"sit_{n}steps_mmd_s2_freeendpoint_{tag}_seed{s}"
                arms[arm] = (load(O / f"scores/{name}_val10k.json")["fid"], O / f"scores/{name}_heldout.json", O / f"controls/{name}.json")
            for arm, (fid, held, ctrl) in arms.items():
                c = load(ctrl) if ctrl else {}
                g = c.get("guidance_strength", {})
                rows.append(dict(model="sit", guidance=1.375, nfe=n, seed=s, arm=arm, method_version=c.get("method_version", "s2_freeendpoint_v1"),
                                 fid10k=fid, heldout_mmd=load(held)["heldout_mmd"], train_steps=c.get("steps"), val_cost_start=c.get("val_cost_start"),
                                 val_cost=c.get("val_cost"), per_step_scale=json.dumps([round(v, 4) for v in g["per_step_scale"]]) if g else "",
                                 output_row_strength=json.dumps([round(v, 4) for v in g["output_row_strength"]]) if g else "",
                                 step1_z=json.dumps([round(float(price[(str(n), str(s), f"step{j}")]["z"]), 2) for j in range(n)]) if arm == "relaxed" else "",
                                 step1_price_rel=float(price[(str(n), str(s), "total")]["price_rel"]) if arm == "relaxed" else "",
                                 sigma_N=(c.get("denoiser_form") or {}).get("a", [None])[-1] if c else None))
    with open(O / "trial_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    gate = {}
    for n in (4, 6):
        v = {a: {k: np.array([r[k] for r in rows if r["nfe"] == n and r["arm"] == a]) for k in ("fid10k", "heldout_mmd")} for a in ("s2", "relaxed", "continued")}
        out = {}
        for other in ("relaxed", "continued"):
            d = v["s2"]["fid10k"].mean() - v[other]["fid10k"].mean()
            se = math.sqrt(v["s2"]["fid10k"].var(ddof=1) / 3 + v[other]["fid10k"].var(ddof=1) / 3)
            out[other] = dict(fid_gain=float(d), se=se, gain_over_se=float(d / se), mmd_s2=float(v["s2"]["heldout_mmd"].mean()),
                              mmd=float(v[other]["heldout_mmd"].mean()), mmd_no_worse=bool(v[other]["heldout_mmd"].mean() <= v["s2"]["heldout_mmd"].mean()))
        d = v["continued"]["fid10k"].mean() - v["relaxed"]["fid10k"].mean()
        se = math.sqrt(v["continued"]["fid10k"].var(ddof=1) / 3 + v["relaxed"]["fid10k"].var(ddof=1) / 3)
        out["relaxed_vs_continued"] = dict(fid_gain=float(d), se=se, gain_over_se=float(d / se))
        out["means"] = {a: dict(fid10k=float(x["fid10k"].mean()), fid10k_sd=float(x["fid10k"].std(ddof=1)), heldout_mmd=float(x["heldout_mmd"].mean()),
                                heldout_mmd_sd=float(x["heldout_mmd"].std(ddof=1))) for a, x in v.items()}
        out["pass"] = bool(out["relaxed"]["gain_over_se"] > 2 and out["relaxed"]["mmd_no_worse"])
        gate[n] = out
    ref = [r for r in csv.DictReader(open(M / "docs/tracker/cfg_summary.csv")) if r["cfg"] == "2.0" and r["eval_cfg"] == "2.0" and r["objective"] == "mmd"
           and r["endpoint"] == "free" and r["nfe"] in ("4", "6")]
    result = dict(gate=gate, passes=all(g["pass"] for g in gate.values()), reference_cfg2=[{k: r[k] for k in ("nfe", "fid", "fid_sd", "space", "source")} for r in ref],
                  plain_name="relaxed guidance STEP 2 trial gate", registry_row="none", definitions=__doc__)
    (O / "trial_gate.json").write_text(json.dumps(stamp(result), indent=1))
    print("| NFE | seed | arm | FID-10k | held-out MMD | learned per-step scale s_j | output-row strength | STEP 1 z per step |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['nfe']} | {r['seed']} | {r['arm']} | {r['fid10k']:.3f} | {r['heldout_mmd']:.3g} | {r['per_step_scale']} | {r['output_row_strength']} | {r['step1_z']} |")
    print(json.dumps({n: {k: g[k] for k in ("relaxed", "continued", "relaxed_vs_continued", "pass")} for n, g in gate.items()}, indent=1))
    print(json.dumps(result["reference_cfg2"]))


if __name__ == "__main__":
    main()
