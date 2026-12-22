"""Append Directive H rows to docs/REGISTRY.csv: python results/experiments/hparam_tuning/register.py screen | confirm
screen: FID-10k per setting and NFE (selection measure, diagnostic-only); confirm: FID-50k per recipe, model, NFE and solver family.
The default rows of confirm rescore registered converged_reruns numbers, so they are diagnostic-only. Refuses to append a group twice."""
import csv
import json
import sys
from pathlib import Path

M = Path("/scratch/gpfs/FHEIDE/AJOSHI/workspace/oc_ode_sampler")
E, REG = M / "results/experiments/hparam_tuning", M / "docs/REGISTRY.csv"
SPACE = {"S2": "S2 full-history", "S4": "S4 unrestricted causal", "S2 + AFS": "S2 full-history, analytic first step"}

if __name__ == "__main__":
    part = sys.argv[1]
    feeds = f"tracker hparam_{part}"
    with open(REG, newline="") as f:
        reader = csv.DictReader(f)
        cols, old = reader.fieldnames, list(reader)
    assert not any(r["feeds"] == feeds for r in old), "already registered"
    last = max(int(r["row_id"][1:]) for r in old)
    commit = json.loads((E / "screen/picks.json").read_text())["code_commit"][:7]
    new = []
    for r in csv.DictReader(open(E / part / f"hparam_{part}.csv")):
        sit = part == "screen" or r["model"] == "sit"
        row = dict(claim="training procedure tuning", feeds=feeds, model="sit" if sit else "edm2", nfe=r["nfe"], cost="MMD", control_space=SPACE[r["solver"]], endpoint="free",
                   cfg="1.375" if sit else "autoguidance 1.4", results_files=f"results/experiments/hparam_tuning/{part}/hparam_{part}.csv", code_commit=commit)
        if part == "screen":
            row.update(plain_name=f"validation FID-10k, {r['solver']} at {r['nfe']} steps, {r['factor']}: {r['setting']}", method="ours", seeds="2 seeds (123, 124)",
                       value=r["fid10k"], sd=r["fid10k_sd"], metric="FID-10k (validation noise)", protocol="48,000 training noises from the Euler start; selection only",
                       control_files="results/experiments/hparam_tuning/screen/controls", status="diagnostic-only", notes=f"verdict: {r['verdict']}; rules: results/experiments/hparam_tuning/rules.md")
        else:
            default = r["recipe"] == "default"
            row.update(plain_name=f"FID-50k, {r['solver']}, {r['model']} {r['nfe']} steps, {r['recipe']} training recipe", method="ours", seeds="3 seeds (123, 124, 125)",
                       value=r["fid50k"], sd=r["fid50k_sd"], metric="FID-50k", protocol="48,000 training noises from the Euler start",
                       control_files="results/experiments/" + ("converged_reruns/controls" if default else "hparam_tuning/confirm/controls"), status="diagnostic-only",
                       notes=("controls reused from converged_reruns, rescored" if default else "every Stage A pick together") + f"; blow-ups {r['blow_ups']} of 3")
        last += 1
        new.append(dict(row, row_id=f"R{last}"))
    with open(REG, "a", newline="") as f:
        csv.DictWriter(f, cols, restval="").writerows(new)
    print(new[0]["row_id"], new[-1]["row_id"], len(new))
