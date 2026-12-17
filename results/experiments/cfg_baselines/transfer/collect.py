"""Section 3.3 transfer test, SiT-XL/2, NFE 4: every method trained at CFG 1.375 and 2.0, each evaluated at 1.375 and 2.0.
Run from the repo root. Writes transfer/transfer.csv and transfer/transfer.md.

Transfer ΔFID (eval 2.0) = FID(trained 1.375, evaluated 2.0) − FID(trained 2.0, evaluated 2.0), seed-paired, mean ± SE.
Also the reverse direction (eval 1.375). Ours: results/experiments/cfg_ablation (+ step3) seeds 123-125. LD3 / DSS: src adapters
(scripts/train_baseline.py) trained on the guided SiT at the stated scale (DSS: the official trainer forces CFG 1.0; the adapter
uses the backbone's guidance). Unguided official DSS (seed 0) evaluated at 1.0 and 1.375 is listed separately.
"""
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from provenance import code_commit  # noqa: E402

E = ROOT / "results/experiments/cfg_baselines"
SEEDS = (123, 124, 125)


def fid(p):
    p = Path(p)
    return json.loads(p.read_text())["fid"] if p.exists() else math.nan


def path(method, t, g, s):
    if method == "ours":
        d = E / "step3/scores" if g in ("1.25", "1.5", "1.75") else ROOT / "results/experiments/cfg_ablation/scores"
        return d / f"g{t}_N4_mmd_free_s{s}_at{g}.json"
    tt, gg = t.replace(".", "p"), g.replace(".", "p")
    return E / "step2" / f"sitcfg{tt}_4steps_{method}_adapter_seed{s}_eval{gg}.json"


def ms(v):
    v = [x for x in v if not math.isnan(x)]
    if not v:
        return math.nan, math.nan, 0
    m = sum(v) / len(v)
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) / math.sqrt(len(v)) if len(v) > 1 else math.nan), len(v)


rows = []
for method in ("ours", "ld3", "dss"):
    f = {(t, g): [fid(path(method, t, g, s)) for s in SEEDS] for t in ("1.375", "2.0") for g in ("1.375", "2.0")}
    r = dict(method=method)
    for (t, g), v in f.items():
        m, se, n = ms(v)
        r[f"train{t}_eval{g}"], r[f"train{t}_eval{g}_se"], r[f"train{t}_eval{g}_n"] = m, se, n
    for g, a, b in (("2.0", "1.375", "2.0"), ("1.375", "2.0", "1.375")):
        d = [x - y for x, y in zip(f[(a, g)], f[(b, g)])]
        r[f"dfid_eval{g}"], r[f"dfid_eval{g}_se"], r[f"dfid_eval{g}_n"] = ms(d)
    rows.append(r)
un = {g: fid(E / "transfer" / f"dss_unguided_official_4steps_seed0_eval{g.replace('.', 'p')}.json") for g in ("1.0", "1.375")}
cc = code_commit()["code_commit"]
with open(E / "transfer/transfer.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]) + ["code_commit"])
    w.writeheader()
    for r in rows:
        w.writerow({**{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()}, "code_commit": cc})
fmt = lambda m, se: "n/a" if math.isnan(m) else (f"{m:.2f} ± {se:.2f}" if not math.isnan(se) else f"{m:.2f}")  # noqa: E731
md = ["# Transfer test (Section 3.3): SiT-XL/2, NFE 4, FID-50k, mean ± SE over training seeds", "", f"code_commit {cc}", "",
      "| method | trained 1.375 → eval 1.375 | trained 2.0 → eval 1.375 | trained 1.375 → eval 2.0 | trained 2.0 → eval 2.0 | ΔFID at eval 2.0 (1.375-trained − 2.0-trained) | ΔFID at eval 1.375 (2.0-trained − 1.375-trained) | seeds |",
      "|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['method']} | " + " | ".join(fmt(r[f'train{t}_eval{g}'], r[f'train{t}_eval{g}_se']) for g in ('1.375', '2.0') for t in ('1.375', '2.0'))
              + f" | {fmt(r['dfid_eval2.0'], r['dfid_eval2.0_se'])} | {fmt(r['dfid_eval1.375'], r['dfid_eval1.375_se'])} | {r['dfid_eval2.0_n']} |")
md += ["", f"Unguided official DSS (trained at CFG 1.0 by its official trainer, seed 0, single seed): eval 1.0 FID {fmt(un['1.0'], math.nan)}, eval 1.375 FID {fmt(un['1.375'], math.nan)}.",
       "GAS: not run — failed the setup check (gas/gate_N4.json), as GS did."]
(E / "transfer/transfer.md").write_text("\n".join(md))
print("\n".join(md))
