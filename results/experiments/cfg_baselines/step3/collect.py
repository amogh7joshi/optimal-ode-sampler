"""Our transfer matrix (SiT-XL/2, paper solver, MMD, free endpoint): trained at CFG {1.0, 1.375, 2.0, 3.0} x evaluated at
{1.0, 1.25, 1.375, 1.5, 1.75, 2.0, 3.0}, NFE 4 and 6, FID-50k mean ± SE over 3 training seeds. Run from the repo root.

Controls: results/experiments/cfg_ablation/controls/g<t>_N<n>_mmd_free_s<seed>.json. Scores at 1.0 / 1.375 / 2.0 / 3.0:
cfg_ablation/scores/<name>_at<g>.json; at 1.25 / 1.5 / 1.75: cfg_baselines/step3/scores/<name>_at<g>.json.
Writes step3/matrix.csv and step3/matrix.md; transfer = FID(trained at t, evaluated at g) - FID(trained at g, evaluated at g).
"""
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from provenance import code_commit  # noqa: E402

TRAIN, EVAL, NFES, SEEDS = ("1.0", "1.375", "2.0", "3.0"), ("1.0", "1.25", "1.375", "1.5", "1.75", "2.0", "3.0"), (4, 6), (123, 124, 125)
OLD, NEW, OUT = ROOT / "results/experiments/cfg_ablation/scores", ROOT / "results/experiments/cfg_baselines/step3/scores", ROOT / "results/experiments/cfg_baselines/step3"


def fid(t, n, s, g):
    name = f"g{t}_N{n}_mmd_free_s{s}_at{g}.json"
    p = (NEW if g in ("1.25", "1.5", "1.75") else OLD) / name
    return json.loads(p.read_text())["fid"] if p.exists() else math.nan


def ms(v):
    v = [x for x in v if not math.isnan(x)]
    if not v:
        return math.nan, math.nan, 0
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else math.nan
    return m, sd / math.sqrt(len(v)), len(v)


rows = []
for n in NFES:
    for t in TRAIN:
        for g in EVAL:
            per = [fid(t, n, s, g) for s in SEEDS]
            m, se, k = ms(per)
            diag = ms([fid(g, n, s, g) for s in SEEDS]) if g in TRAIN else (math.nan, math.nan, 0)
            d = [a - b for a, b in zip(per, [fid(g, n, s, g) for s in SEEDS])] if g in TRAIN else []
            dm, dse, _ = ms(d) if d else (math.nan, math.nan, 0)
            rows.append(dict(nfe=n, train_cfg=t, eval_cfg=g, fid_mean=m, fid_se=se, n_seeds=k, fid_seeds=" / ".join(f"{x:.3f}" for x in per),
                             transfer_vs_own=dm if t != g else 0.0, transfer_se=dse if t != g else 0.0))
with open(OUT / "matrix.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]) + ["code_commit"])
    w.writeheader()
    for r in rows:
        w.writerow({**{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()}, "code_commit": code_commit()["code_commit"]})
md = [f"# Our transfer matrix (SiT-XL/2, MMD, paper solver, free endpoint): FID-50k mean ± SE over 3 training seeds", "",
      f"code_commit {code_commit()['code_commit']}. Rows: training CFG; columns: evaluation CFG. Bold = trained at the evaluation CFG.", ""]
for n in NFES:
    md += [f"## NFE {n}", "", "| trained at ↓ / evaluated at → | " + " | ".join(EVAL) + " |", "|---" * (len(EVAL) + 1) + "|"]
    for t in TRAIN:
        cells = []
        for g in EVAL:
            r = next(x for x in rows if x["nfe"] == n and x["train_cfg"] == t and x["eval_cfg"] == g)
            c = f"{r['fid_mean']:.2f} ± {r['fid_se']:.2f}"
            cells.append(f"**{c}**" if t == g else c + (f" (Δ {r['transfer_vs_own']:+.2f} ± {r['transfer_se']:.2f})" if g in TRAIN else ""))
        md.append(f"| {t} | " + " | ".join(cells) + " |")
    md.append("")
(OUT / "matrix.md").write_text("\n".join(md))
print("\n".join(md))
