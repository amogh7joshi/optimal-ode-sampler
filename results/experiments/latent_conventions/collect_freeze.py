"""Directive B STEP 1 readout (CPU): S4 vs matched S2 (free endpoint), FID-50k per seed, and the pre-registered freeze rule
(predictions.md): per cell d = mean S2 - mean S4, SE = sqrt(sd_S2^2 / 3 + sd_S4^2 / 3); beats: d > 2 SE; worse: -d > 2 SE.
Adopt S4 iff it beats S2 in >= 3 of 4 cells and is worse in none. Also the literal reading of "never worse" (S4 mean <= S2 mean).
Writes freeze/freeze.json and tracker/latent_freeze.csv."""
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
CFG, END = "results/experiments/cfg_ablation/scores", "results/experiments/endpoint/scores"
CELLS = {("sit", 4): (CFG + "/g1.375_N4_mmd_free_s{s}_at1.375.json", CFG + "/g1.375_N4_mmd_S4_s{s}_at1.375.json"),
         ("sit", 6): (CFG + "/g1.375_N6_mmd_free_s{s}_at1.375.json", CFG + "/g1.375_N6_mmd_S4_s{s}_at1.375.json"),
         ("edm2", 4): (END + "/edm2_N4_s{s}_A1_50k.json", "results/experiments/latent_conventions/scores/edm2_4steps_mmd_s4_seed{s}_50k.json"),
         ("edm2", 6): (END + "/edm2_N6_s{s}_A1_50k.json", "results/experiments/latent_conventions/scores/edm2_6steps_mmd_s4_seed{s}_50k.json")}
SEEDS = (123, 124, 125)

rows, cells = [], []
for (model, n), (s2, s4) in CELLS.items():
    fid = {}
    for space, tmpl in (("S2", s2), ("S4", s4)):
        fid[space] = []
        for s in SEEDS:
            d = json.loads((M / tmpl.format(s=s)).read_text())
            fid[space].append(d["fid"])
            rows.append(dict(model=model, nfe=n, space=space, seed=s, fid50k=d["fid"], fd_dinov2_50k=d.get("fd_dinov2"), score_file=tmpl.format(s=s)))
    m2, m4, sd2, sd4 = st.mean(fid["S2"]), st.mean(fid["S4"]), st.stdev(fid["S2"]), st.stdev(fid["S4"])
    d, se = m2 - m4, (sd2 ** 2 / 3 + sd4 ** 2 / 3) ** 0.5
    cells.append(dict(model=model, nfe=n, s2_mean=m2, s2_sd=sd2, s4_mean=m4, s4_sd=sd4, diff_s2_minus_s4=d, se=se, z=d / se,
                      beats=d > 2 * se, worse=-d > 2 * se, worse_literal=m4 > m2))
    rows.append(dict(model=model, nfe=n, space="S2", seed="mean", fid50k=m2, fid50k_sd=sd2))
    rows.append(dict(model=model, nfe=n, space="S4", seed="mean", fid50k=m4, fid50k_sd=sd4, diff_s2_minus_s4=d, se=se, z=d / se,
                     beats=d > 2 * se, worse=-d > 2 * se))
n_beats = sum(c["beats"] for c in cells)
adopt = n_beats >= 3 and not any(c["worse"] for c in cells)
adopt_literal = n_beats >= 3 and not any(c["worse_literal"] for c in cells)
verdict = dict(n_beats=n_beats, n_worse=sum(c["worse"] for c in cells), adopt_S4=adopt, adopt_S4_literal_reading=adopt_literal)
(E / "freeze").mkdir(exist_ok=True)
(E / "freeze/freeze.json").write_text(json.dumps(stamp(dict(cells=cells, verdict=verdict, rows=rows, rule=__doc__, plain_name="S4 vs S2 freeze rule",
                                                            registry_row="none")), indent=1))
(E / "tracker").mkdir(exist_ok=True)
keys = ["model", "nfe", "space", "seed", "fid50k", "fid50k_sd", "fd_dinov2_50k", "diff_s2_minus_s4", "se", "z", "beats", "worse", "score_file"]
with open(E / "tracker/latent_freeze.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    w.writerow(dict(model="verdict", space="adopt S4" if adopt else "keep S2", seed=f"beats {n_beats}/4, worse {verdict['n_worse']}/4"))
for c in cells:
    print(f"{c['model']} N{c['nfe']}: S2 {c['s2_mean']:.3f}±{c['s2_sd']:.3f}  S4 {c['s4_mean']:.3f}±{c['s4_sd']:.3f}  d {c['diff_s2_minus_s4']:+.3f}  z {c['z']:+.2f}  beats {c['beats']} worse {c['worse']}")
print(verdict)
