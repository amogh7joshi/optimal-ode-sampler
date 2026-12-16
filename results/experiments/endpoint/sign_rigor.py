"""Sign-prediction rigor: does the sign of dJ/dt_N at the conventional endpoint (A2) predict the direction of the learned sigma_N (A1)?

python results/experiments/endpoint/sign_rigor.py        (from the repo root; writes results/experiments/endpoint/sign_rigor.md)

Inputs: sens_batch/<name>.json (scripts/endpoint_sensitivity.py --n 256 --batch-size 32 on the A2 control, see batch_std.sbatch) and
the matching A1 control (learned sigma_N = denoiser_form a[-1]). For <m>_N<n>_s<s>_A2 the A1 is <m>_N<n>_s<s>_A1; for *_A2_st600 it is
the same-seed *_A1_st600 if present, else the same-seed wall-budget *_A1.
Prediction: dJ/dsigma_N < 0 (equivalently dJ/dt_N > 0) predicts a learned sigma_N above the conventional endpoint (EDM2 0.002, SiT 1e-5).
Per run: dJ/dt_N (n = 256), std of the per-batch dJ/dt_N (batches of 32, ddof = 1), SE = std / sqrt(k), |dJ/dt_N| / std and / SE.
Regimes, with BOTH criteria: signal = |dJ/dt_N| > 2 * batch-std (literal) or > 2 * SE; flat = the rest. Accuracy is reported per regime
and per model (NFE 3 is included wherever it qualifies; the tables list every run with its NFE).
"""
import json
import re
from collections import defaultdict
from pathlib import Path

E = Path(__file__).resolve().parent
CONV = dict(edm2=0.002, sit=1e-5)
rows = []
for f in sorted((E / "sens_batch").glob("*_A2*.json"), key=lambda p: p.name):
    m = re.fullmatch(r"(\w+?)_N(\d+)_s(\d+)_A2(_st600)?", f.stem)
    model, nfe, seed, st = m[1], int(m[2]), int(m[3]), bool(m[4])
    a1 = [E / "controls" / f"{model}_N{nfe}_s{seed}_A1{suf}.json" for suf in (("_st600", "") if st else ("",))]
    a1 = next((p for p in a1 if p.exists()), None)
    if a1 is None:
        print("no A1 control for", f.stem)
        continue
    d, b = json.loads(f.read_text()), json.loads(f.read_text())["batch"]
    learned = json.loads(a1.read_text())["denoiser_form"]["a"][-1]
    dt, std, se = d["S2"]["dJ_dt_N"], b["dJ_dt_N_std"], b["dJ_dt_N_se"]
    rows.append(dict(model=model, nfe=nfe, seed=seed, name=f.stem, a1=a1.stem, dt=dt, ds=d["S2"]["dJ_dsigma_N"], mean_b=b["dJ_dt_N_mean"], std=std, se=se,
                     z_std=abs(dt) / std, z_se=abs(dt) / se, k=b["k"], learned=learned,
                     pred="above" if d["S2"]["dJ_dsigma_N"] < 0 else "below", obs="above" if learned > CONV[model] else "below"))
    rows[-1]["ok"] = rows[-1]["pred"] == rows[-1]["obs"]

out = ["# Sign-prediction rigor: dJ/dt_N (A2, conventional endpoint) vs the direction of the learned sigma_N (A1)", "",
       f"dJ/dt_N on the first 256 test noises; std = std (ddof 1) of dJ/dt_N over the disjoint batches of 32 samples "
       "(k batches), SE = std / sqrt(k). Prediction: dJ/dsigma_N < 0 -> learned sigma_N above the conventional endpoint "
       "(EDM2 0.002, SiT 1e-5). `flat` = the criterion's complement.", ""] if rows else ["No sens_batch files yet."]


def acc(rs):
    return f"{sum(r['ok'] for r in rs)}/{len(rs)}" + (f" = {sum(r['ok'] for r in rs) / len(rs):.0%}" if rs else "")


if rows:
    out += ["## Accuracy by regime", "", "| model | criterion | signal: |dJ/dt_N| > 2x (n correct) | flat: rest (n correct) | flat runs by NFE |", "|---|---|---|---|---|"]
    for model in [*CONV, "all"]:
        rs = [r for r in rows if model in (r["model"], "all")]
        for crit, key in (("2 x batch-std (literal)", "z_std"), ("2 x SE", "z_se")):
            sig, flat = [r for r in rs if r[key] > 2], [r for r in rs if r[key] <= 2]
            by = defaultdict(int)
            for r in flat:
                by[r["nfe"]] += 1
            out.append(f"| {model} | {crit} | {acc(sig)} | {acc(flat)} | {', '.join(f'N{n}:{c}' for n, c in sorted(by.items())) or '-'} |")
    out += ["", "NFE 3 runs (included in the above where they qualify):", ""]
    n3 = [r for r in rows if r["nfe"] == 3]
    out += [f"- {r['name']}: |dJ/dt_N|/std = {r['z_std']:.2f}, /SE = {r['z_se']:.2f}, pred {r['pred']}, observed {r['obs']} (learned {r['learned']:.3g})" for r in n3] or ["- none yet"]
    out += ["", "## Per run", "", "| run | A1 control | dJ/dt_N | batch std | SE | |dJ/dt_N|/std | |dJ/dt_N|/SE | predicted | learned sigma_N | observed | match |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["model"], r["nfe"], r["name"])):
        out.append(f"| {r['name']} | {r['a1']} | {r['dt']:.3e} | {r['std']:.3e} | {r['se']:.3e} | {r['z_std']:.2f} | {r['z_se']:.2f} | {r['pred']} | {r['learned']:.4g} | {r['obs']} | {'yes' if r['ok'] else 'no'} |")
(E / "sign_rigor.md").write_text("\n".join(out) + "\n")
print(f"{len(rows)} runs -> {E / 'sign_rigor.md'}")
